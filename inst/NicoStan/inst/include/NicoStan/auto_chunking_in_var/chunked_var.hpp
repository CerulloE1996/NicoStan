#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// Chunking inside stan::math::var. A chain of row-wise functions over R rows is held as one expression; it is
//// evaluated chunk by chunk, forward and then backward on the same chunk, as in BayesMVP's chunk loop:
////   - workspaces of one chunk per intermediate, bound to one reusable buffer per thread;
////   - per chunk: the forward values, then straight away the backward with each function's own derivative;
////   - partials of the R-row leaves written into the chunk's own rows; partials of small leaves accumulated;
////   - the log density accumulated as one double.
//// Chunks are reduce_sum_static's own pieces (TBB's halving), chunk_size = ceiling(N / N_chunks); a container of
//// R >= chunk_size rows is cut into pieces of at most ceiling(R / N_chunks) rows, a smaller one is one piece.
//// Anything that is not a known reader evaluates the expression coefficient by coefficient (element node), so
//// every model runs, with Stan's own values and gradients.
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/hooks.hpp>
#include <stan/math/rev.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/expm1.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log_inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/Phi.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace nico {
namespace chunked_var {

using stan::math::var;
using stan::math::vari;

////
//// ---- The run-time settings of the process, set by NicoStan before each phase: the model's N and N_chunks ----
////
struct settings_t {

      int N = 0;
      int N_chunks = 1;

};

inline settings_t& nico_settings() {

      static settings_t the_settings;
      return the_settings;

}

////
//// ---- The pieces of R rows: reduce_sum_static's own (TBB simple_partitioner: halve while size > chunk size) --
////
struct pieces_t {

      int n_pieces = 0;
      int* begin = nullptr;
      int* size = nullptr;
      int max_size = 0;

};

inline void nico_halve_into_pieces(int b, int e, int chunk, std::vector<int>& begins, std::vector<int>& sizes) {

      if (e - b > chunk) {
            const int middle = b + (e - b) / 2;
            nico_halve_into_pieces(b, middle, chunk, begins, sizes);
            nico_halve_into_pieces(middle, e, chunk, begins, sizes);
      } else {
            begins.push_back(b);
            sizes.push_back(e - b);
      }

}

inline pieces_t nico_pieces_of(int R) {

      pieces_t p;
      std::vector<int> begins, sizes;
      const settings_t& s = nico_settings();
      const int chunk_size_of_N = (s.N_chunks <= 1 || s.N <= 0) ? std::numeric_limits<int>::max()
                                                               : (s.N + s.N_chunks - 1) / s.N_chunks;
      if (R < chunk_size_of_N) {
            begins.push_back(0);
            sizes.push_back(R);
      } else {
            const int chunk_of_R = (R + s.N_chunks - 1) / s.N_chunks;
            nico_halve_into_pieces(0, R, chunk_of_R, begins, sizes);
      }
      auto& arena = stan::math::ChainableStack::instance_->memalloc_;
      p.n_pieces = static_cast<int>(begins.size());
      p.begin = arena.alloc_array<int>(p.n_pieces);
      p.size = arena.alloc_array<int>(p.n_pieces);
      for (int c = 0; c < p.n_pieces; ++c) {
            p.begin[c] = begins[c];
            p.size[c] = sizes[c];
            if (sizes[c] > p.max_size) p.max_size = sizes[c];
      }
      return p;

}

template <typename T>
inline T* nico_arena_array(std::size_t n) {

      return stan::math::ChainableStack::instance_->memalloc_.alloc_array<T>(n > 0 ? n : 1);

}

template <typename T, typename... Args>
inline T* nico_arena_new(Args&&... args) {

      void* memory = stan::math::ChainableStack::instance_->memalloc_.alloc(sizeof(T));
      return new (memory) T(std::forward<Args>(args)...);

}

using vector_d_map = Eigen::Map<Eigen::Matrix<double, -1, 1>>;

////
//// ---- Nodes of the expression: values and gradients of one chunk each, bound to the thread's workspace -------
////
//// (val_ and grad_ point into one workspace per thread, made once and re-used by every evaluation; each closing
////  binds the nodes it evaluates first, nico_workspace_scope below)
struct leaf;

struct node {

      int R_;
      int capacity_;
      double* val_;
      double* grad_;
      std::uint64_t walk_;

      node(int R, int capacity) : R_(R), capacity_(capacity), val_(nullptr), grad_(nullptr), walk_(0) {}
      virtual void forward(int b, int n) = 0;
      virtual void backward(int b, int n) = 0;
      virtual void collect_leaves(std::vector<leaf*>& leaves) = 0;
      //// this node and every node it reads, each once per walk
      virtual void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) = 0;
      //// the doubles of its workspace: val_ and grad_ of one chunk (at least one double each)
      std::size_t rows_of_workspace() const {

            return capacity_ > 0 ? static_cast<std::size_t>(capacity_) : std::size_t{1};

      }
      virtual std::size_t n_workspace() const { return 2 * rows_of_workspace(); }
      virtual void bind_workspace(double* w) {

            val_ = w;
            grad_ = w + rows_of_workspace();

      }
      bool first_visit(std::uint64_t walk) {

            if (walk_ == walk) return false;
            walk_ = walk;
            return true;

      }

};

////
//// ---- Leaves: what the expression reads; their partials are kept by the leaf over the whole pass -------------
////
//// A lazy leaf has no partials array until a closing needs one (a sum, a density, a reduction: the scalar's
//// adjoint is not known yet); read element by element, its backward adds the chunk's gradient straight into its
//// varis' adjoints. A leaf read twice in one expression keeps an array (one contiguous accumulation).
struct leaf : public node {

      int n_partials_;
      bool lazy_;
      double* partials_;
      vari** varis_;

      pieces_t partial_pieces_;

      leaf(int R, int capacity, int n_partials, bool lazy)
          : node(R, capacity), n_partials_(n_partials), lazy_(lazy),
            partials_(lazy ? nullptr : nico_arena_array<double>(n_partials)),
            varis_(nico_arena_array<vari*>(n_partials)), partial_pieces_(nico_pieces_of(n_partials)) {}
      void collect_leaves(std::vector<leaf*>& leaves) override {

            for (leaf* l : leaves) {
                  if (l == this) {
                        lazy_ = false;
                        ensure_partials();
                        return;
                  }
            }
            leaves.push_back(this);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (first_visit(walk)) nodes.push_back(this);

      }
      void ensure_partials() {

            if (partials_ == nullptr) partials_ = nico_arena_array<double>(n_partials_);

      }
      void zero_partials() {

            ensure_partials();
            for (int c = 0; c < partial_pieces_.n_pieces; ++c) {
                  vector_d_map(partials_ + partial_pieces_.begin[c], partial_pieces_.size[c]).setZero();
            }

      }
      //// after a closing has taken the partials array as its own: none if lazy, a new zeroed one otherwise
      void hand_over_partials() {

            partials_ = nullptr;
            if (!lazy_) zero_partials();

      }
      //// the adjoints of the leaf's varis += scale * the given partials, chunk by chunk
      void add_to_adjoints(double scale, const double* own) {

            for (int c = 0; c < partial_pieces_.n_pieces; ++c) {
                  const int b = partial_pieces_.begin[c];
                  const int n = partial_pieces_.size[c];
                  for (int k = 0; k < n; ++k) varis_[b + k]->adj_ += scale * own[b + k];
            }

      }

};

////
//// ---- The workspace of the thread: val_ / grad_ of every node of the expression being evaluated --------------
////
//// Made once per thread and re-used by every evaluation (grown when an expression needs more, never shrunk).
//// Each closing binds the nodes it evaluates before the first chunk: one walk visits every node once, the
//// workspace is grown to their total first, then each node gets its own part. An evaluation started inside
//// another on the same thread takes arena arrays instead, as before.
struct workspace_of_the_thread {

      std::vector<double> doubles;
      std::vector<node*> nodes;
      std::uint64_t walk = 0;
      int depth = 0;

};

inline workspace_of_the_thread& nico_workspace_of_the_thread() {

      static thread_local workspace_of_the_thread the_workspace;
      return the_workspace;

}

class nico_workspace_scope {

 public:
      nico_workspace_scope(node* const* roots, int n_roots) : w_(nico_workspace_of_the_thread()) {

            ++w_.walk;
            w_.nodes.clear();
            for (int r = 0; r < n_roots; ++r) {
                  if (roots[r] != nullptr) roots[r]->collect_nodes(w_.nodes, w_.walk);
            }
            std::size_t total = 0;
            for (node* n : w_.nodes) total += n->n_workspace();
            if (w_.depth > 0) {
                  previous_bindings_.reserve(w_.nodes.size());
                  for (node* n : w_.nodes) {
                        if (n->val_ != nullptr) previous_bindings_.emplace_back(n, n->val_);
                  }
            }
            double* base = nullptr;
            if (w_.depth == 0) {
                  if (w_.doubles.size() < total) w_.doubles.resize(total);
                  base = w_.doubles.data();
            } else {
                  base = nico_arena_array<double>(total);
            }
            for (node* n : w_.nodes) {
                  n->bind_workspace(base);
                  base += n->n_workspace();
            }
            ++w_.depth;

      }
      explicit nico_workspace_scope(node* root) : nico_workspace_scope(&root, 1) {}
      ~nico_workspace_scope() {

            for (const auto& binding : previous_bindings_) binding.first->bind_workspace(binding.second);
            --w_.depth;

      }
      nico_workspace_scope(const nico_workspace_scope&) = delete;
      nico_workspace_scope& operator=(const nico_workspace_scope&) = delete;

 private:
      workspace_of_the_thread& w_;
      std::vector<std::pair<node*, double*>> previous_bindings_;

};

//// an R-row vector of var: its partials are written into the chunk's own rows
struct var_vector_leaf : public leaf {

      var_vector_leaf(const Eigen::Matrix<var, -1, 1>& x, int capacity)
          : leaf(static_cast<int>(x.size()), capacity, static_cast<int>(x.size()), true) {

            Eigen::Map<Eigen::Matrix<vari*, -1, 1>>(varis_, n_partials_) = x.vi();

      }
      void forward(int b, int n) override {

            for (int k = 0; k < n; ++k) val_[k] = varis_[b + k]->val_;

      }
      void backward(int b, int n) override {

            if (partials_ != nullptr) {
                  vector_d_map(partials_ + b, n) += vector_d_map(grad_, n);
            } else {
                  for (int k = 0; k < n; ++k) varis_[b + k]->adj_ += grad_[k];
            }

      }

};

//// an R-row vector of data (copied onto the arena, so it outlives stanc's temporaries)
struct data_vector_leaf : public leaf {

      double* x_;

      data_vector_leaf(const Eigen::Matrix<double, -1, 1>& x, int capacity)
          : leaf(static_cast<int>(x.size()), capacity, 0, false),
            x_(nico_arena_array<double>(static_cast<int>(x.size()))) {

            vector_d_map(x_, R_) = x;

      }
      void forward(int b, int n) override {

            vector_d_map(val_, n) = vector_d_map(x_ + b, n);

      }
      void backward(int b, int n) override {}

};

//// a scalar var broadcast over the rows (small: one accumulator)
struct var_scalar_leaf : public leaf {

      var_scalar_leaf(const var& x, int R, int capacity) : leaf(R, capacity, 1, false) {

            varis_[0] = x.vi_;

      }
      void forward(int b, int n) override {

            vector_d_map(val_, n).setConstant(varis_[0]->val_);

      }
      void backward(int b, int n) override {

            partials_[0] += vector_d_map(grad_, n).sum();

      }

};

//// a scalar of data broadcast over the rows
struct data_scalar_leaf : public leaf {

      double x_;

      data_scalar_leaf(double x, int R, int capacity) : leaf(R, capacity, 0, false), x_(x) {}
      void forward(int b, int n) override {

            vector_d_map(val_, n).setConstant(x_);

      }
      void backward(int b, int n) override {}

};

//// a data matrix of R rows times a small var vector (each row needs its own row of X and the whole vector)
struct data_matrix_times_var_vector_leaf : public leaf {

      double* X_;
      int K_;
      double* v_values_;

      data_matrix_times_var_vector_leaf(const Eigen::Matrix<double, -1, -1>& X,
                                        const Eigen::Matrix<var, -1, 1>& v,
                                        int capacity)
          : leaf(static_cast<int>(X.rows()), capacity, static_cast<int>(v.size()), false),
            X_(nico_arena_array<double>(static_cast<int>(X.size()))), K_(static_cast<int>(X.cols())),
            v_values_(nico_arena_array<double>(static_cast<int>(v.size()))) {

            Eigen::Map<Eigen::Matrix<double, -1, -1>>(X_, R_, K_) = X;
            Eigen::Map<Eigen::Matrix<vari*, -1, 1>>(varis_, n_partials_) = v.vi();
            vector_d_map(v_values_, n_partials_) = v.val();

      }
      void forward(int b, int n) override {

            Eigen::Map<Eigen::Matrix<double, -1, -1>> X(X_, R_, K_);
            vector_d_map(val_, n).noalias() = X.middleRows(b, n) * vector_d_map(v_values_, n_partials_);

      }
      void backward(int b, int n) override {

            Eigen::Map<Eigen::Matrix<double, -1, -1>> X(X_, R_, K_);
            vector_d_map(partials_, n_partials_).noalias() += X.middleRows(b, n).transpose()
                                                              * vector_d_map(grad_, n);

      }

};

////
//// ---- Row-wise functions: the value and the derivative of each, Stan Math's own (branches included) ----------
////
struct op_square {

      static double f(double x) { return x * x; }
      static double df(double x, double y) { return 2.0 * x; }

};

struct op_log1p {

      static double f(double x) { return stan::math::log1p(x); }
      static double df(double x, double y) { return 1.0 / (1.0 + x); }

};

struct op_log1m {

      static double f(double x) { return stan::math::log1m(x); }
      static double df(double x, double y) { return -1.0 / (1.0 - x); }

};

struct op_exp {

      static double f(double x) { return std::exp(x); }
      static double df(double x, double y) { return y; }

};

struct op_expm1 {

      static double f(double x) { return stan::math::expm1(x); }
      static double df(double x, double y) { return y + 1.0; }

};

struct op_log {

      static double f(double x) { return std::log(x); }
      static double df(double x, double y) { return 1.0 / x; }

};

struct op_sqrt {

      static double f(double x) { return std::sqrt(x); }
      static double df(double x, double y) { return 0.5 / y; }

};

struct op_inv_logit {

      static double f(double x) { return stan::math::inv_logit(x); }
      static double df(double x, double y) { return y * (1.0 - y); }

};

struct op_log_inv_logit {

      static double f(double x) { return stan::math::log_inv_logit(x); }
      static double df(double x, double y) { return stan::math::inv_logit(-x); }

};

struct op_log1p_exp {

      static double f(double x) { return stan::math::log1p_exp(x); }
      static double df(double x, double y) { return stan::math::inv_logit(x); }

};

struct op_lgamma {

      static double f(double x) { return stan::math::lgamma(x); }
      static double df(double x, double y) { return stan::math::digamma(x); }

};

struct op_minus {

      static double f(double x) { return -x; }
      static double df(double x, double y) { return -1.0; }

};

struct op_add {

      static double f(double a, double b) { return a + b; }
      static double da(double a, double b, double y) { return 1.0; }
      static double db(double a, double b, double y) { return 1.0; }

};

struct op_subtract {

      static double f(double a, double b) { return a - b; }
      static double da(double a, double b, double y) { return 1.0; }
      static double db(double a, double b, double y) { return -1.0; }

};

struct op_multiply {

      static double f(double a, double b) { return a * b; }
      static double da(double a, double b, double y) { return b; }
      static double db(double a, double b, double y) { return a; }

};

struct op_divide {

      static double f(double a, double b) { return a / b; }
      static double da(double a, double b, double y) { return 1.0 / b; }
      static double db(double a, double b, double y) { return -y / b; }

};

template <typename F, typename = void>
struct has_chunk_kernel : std::false_type {};
template <typename F>
struct has_chunk_kernel<F, std::void_t<decltype(&F::value), decltype(&F::derivative)>>
    : std::true_type {};

template <typename F>
struct unary_node : public node {

      node* x_;

      unary_node(node* x) : node(x->R_, x->capacity_), x_(x) {}
      void forward(int b, int n) override {

            x_->forward(b, n);
            if constexpr (has_chunk_kernel<F>::value) {
                  F::value(x_->val_, val_, n);
            } else {
                  for (int k = 0; k < n; ++k) val_[k] = F::f(x_->val_[k]);
            }

      }
      void backward(int b, int n) override {

            if constexpr (has_chunk_kernel<F>::value) {
                  F::derivative(x_->val_, val_, grad_, x_->grad_, n);
            } else {
                  for (int k = 0; k < n; ++k) x_->grad_[k] = grad_[k] * F::df(x_->val_[k], val_[k]);
            }
            x_->backward(b, n);

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            x_->collect_leaves(leaves);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (!first_visit(walk)) return;
            nodes.push_back(this);
            x_->collect_nodes(nodes, walk);

      }

};

template <typename F>
struct binary_node : public node {

      node* a_;
      node* b_;

      binary_node(node* a, node* b) : node(a->R_, a->capacity_), a_(a), b_(b) {}
      void forward(int b, int n) override {

            a_->forward(b, n);
            if (b_ != a_) b_->forward(b, n);
            for (int k = 0; k < n; ++k) val_[k] = F::f(a_->val_[k], b_->val_[k]);

      }
      void backward(int b, int n) override {

            for (int k = 0; k < n; ++k) a_->grad_[k] = grad_[k] * F::da(a_->val_[k], b_->val_[k], val_[k]);
            a_->backward(b, n);
            for (int k = 0; k < n; ++k) b_->grad_[k] = grad_[k] * F::db(a_->val_[k], b_->val_[k], val_[k]);
            b_->backward(b, n);

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            a_->collect_leaves(leaves);
            b_->collect_leaves(leaves);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (!first_visit(walk)) return;
            nodes.push_back(this);
            a_->collect_nodes(nodes, walk);
            b_->collect_nodes(nodes, walk);

      }

};

////
//// ---- The expression the functions return: a genuine Eigen expression of var ---------------------------------
////
struct chunked_state {

      node* root;
      int R;
      pieces_t pieces;
      vari** elements;

};

struct element_node;
inline void nico_materialise(chunked_state* s);

struct chunked_functor {

      using is_nico_chunked = void;
      chunked_state* s_;

      var operator()(Eigen::Index i) const {

            if (s_->elements == nullptr) nico_materialise(s_);
            return var(s_->elements[i]);

      }
      var operator()(Eigen::Index i, Eigen::Index j) const {

            return (*this)(i);

      }

};

}  // namespace chunked_var
}  // namespace nico

namespace Eigen {
namespace internal {

template <>
struct functor_traits<nico::chunked_var::chunked_functor> {

      enum { Cost = 10, PacketAccess = false, IsRepeatable = true };

};

template <>
struct functor_has_linear_access<nico::chunked_var::chunked_functor> {

      enum { ret = 1 };

};

}  // namespace internal
}  // namespace Eigen

namespace nico {
namespace chunked_var {

using chunked_vector = Eigen::CwiseNullaryOp<chunked_functor, Eigen::Matrix<var, -1, 1>>;


inline chunked_vector nico_make_chunked(node* root) {

      chunked_state* s = nico_arena_new<chunked_state>();
      s->root = root;
      s->R = root->R_;
      s->pieces = nico_pieces_of(root->R_);
      s->elements = nullptr;
      return chunked_vector(root->R_, 1, chunked_functor{s});

}

////
//// ---- The element node: the expression read element by element (any reader the table does not know) ----------
////
struct element_node : public vari {

      chunked_state* s_;
      leaf** leaves_;
      int n_leaves_;

      element_node(chunked_state* s, leaf** leaves, int n_leaves)
          : vari(0.0), s_(s), leaves_(leaves), n_leaves_(n_leaves) {}
      void chain() override {

            //// (only the leaves that hold a partials array zero it and add it; the lazy ones add straight away)
            for (int l = 0; l < n_leaves_; ++l) {
                  if (leaves_[l]->partials_ != nullptr) leaves_[l]->zero_partials();
            }
            node* root = s_->root;
            const nico_workspace_scope workspace(root);
            for (int c = 0; c < s_->pieces.n_pieces; ++c) {
                  const int b = s_->pieces.begin[c];
                  const int n = s_->pieces.size[c];
                  bool all_zero = true;
                  for (int k = 0; k < n; ++k) {
                        root->grad_[k] = s_->elements[b + k]->adj_;
                        if (root->grad_[k] != 0.0) all_zero = false;
                  }
                  if (all_zero) continue;
                  root->forward(b, n);
                  root->backward(b, n);
            }
            for (int l = 0; l < n_leaves_; ++l) {
                  if (leaves_[l]->partials_ != nullptr) leaves_[l]->add_to_adjoints(1.0, leaves_[l]->partials_);
            }

      }

};

inline void nico_materialise(chunked_state* s) {

      std::vector<leaf*> leaves;
      s->root->collect_leaves(leaves);
      leaf** leaf_array = nico_arena_array<leaf*>(static_cast<int>(leaves.size()));
      for (size_t l = 0; l < leaves.size(); ++l) leaf_array[l] = leaves[l];
      new element_node(s, leaf_array, static_cast<int>(leaves.size()));
      s->elements = nico_arena_array<vari*>(s->R);
      const nico_workspace_scope workspace(s->root);
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            s->root->forward(b, n);
            for (int k = 0; k < n; ++k) s->elements[b + k] = new vari(s->root->val_[k], false);
      }

}

////
//// ---- The scalar node: a sum over the rows closes the chain, evaluated exactly as BayesMVP's chunk loop ------
////
struct scalar_node : public vari {

      int n_leaves_;
      leaf** leaves_;
      double** leaf_partials_;

      scalar_node(double value, int n_leaves)
          : vari(value), n_leaves_(n_leaves), leaves_(nico_arena_array<leaf*>(n_leaves)),
            leaf_partials_(nico_arena_array<double*>(n_leaves)) {}
      void chain() override {

            for (int l = 0; l < n_leaves_; ++l) leaves_[l]->add_to_adjoints(adj_, leaf_partials_[l]);

      }

};

inline var nico_sum(const chunked_vector& x) {

      chunked_state* s = x.functor().s_;
      node* root = s->root;
      std::vector<leaf*> leaves;
      root->collect_leaves(leaves);
      for (leaf* l : leaves) l->zero_partials();
      const nico_workspace_scope workspace(root);
      double total = 0.0;
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            root->forward(b, n);
            total += vector_d_map(root->val_, n).sum();
            vector_d_map(root->grad_, n).setOnes();
            root->backward(b, n);
      }
      int n_with_partials = 0;
      for (leaf* l : leaves) if (l->n_partials_ > 0) ++n_with_partials;
      scalar_node* out = new scalar_node(total, n_with_partials);
      int j = 0;
      for (leaf* l : leaves) {
            if (l->n_partials_ == 0) continue;
            out->leaves_[j] = l;
            if (l->lazy_) {
                  out->leaf_partials_[j] = l->partials_;
                  l->hand_over_partials();
            } else {
                  out->leaf_partials_[j] = nico_arena_array<double>(l->n_partials_);
                  for (int c = 0; c < l->partial_pieces_.n_pieces; ++c) {
                        const int pb = l->partial_pieces_.begin[c];
                        const int pn = l->partial_pieces_.size[c];
                        vector_d_map(out->leaf_partials_[j] + pb, pn) = vector_d_map(l->partials_ + pb, pn);
                  }
            }
            ++j;
      }
      return var(out);

}

////
//// ---- Operands as nodes --------------------------------------------------------------------------------------
////
template <typename T>
inline node* nico_as_node(const T& x, int R, int capacity) {

      using D = std::decay_t<T>;
      if constexpr (is_chunked_v<D>) {
            return x.functor().s_->root;
      } else if constexpr (std::is_same<D, var>::value) {
            return nico_arena_new<var_scalar_leaf>(x, R, capacity);
      } else if constexpr (std::is_arithmetic<D>::value) {
            return nico_arena_new<data_scalar_leaf>(static_cast<double>(x), R, capacity);
      } else if constexpr (is_var_vector_v<D>) {
            const Eigen::Matrix<var, -1, 1> x_plain = x;
            return nico_arena_new<var_vector_leaf>(x_plain, capacity);
      } else {
            const Eigen::Matrix<double, -1, 1> x_plain = x;
            return nico_arena_new<data_vector_leaf>(x_plain, capacity);
      }

}

template <typename T>
inline int nico_rows_of(const T& x) {

      if constexpr (std::is_arithmetic<std::decay_t<T>>::value || std::is_same<std::decay_t<T>, var>::value) {
            return -1;
      } else {
            return static_cast<int>(x.size());
      }

}

inline int nico_capacity_for(int R) {

      return nico_pieces_of(R).max_size;

}

////
//// ---- The functions that build the expression ----------------------------------------------------------------
////
template <typename TX, typename TV>
inline chunked_vector nico_data_matrix_times_var_vector(const TX& X_in, const TV& v_in) {

      const Eigen::Matrix<double, -1, -1> X = X_in;
      const Eigen::Matrix<var, -1, 1> v = v_in;
      stan::math::check_size_match("multiply", "Columns of X", X.cols(), "Rows of v", v.size());
      const int R = static_cast<int>(X.rows());
      return nico_make_chunked(nico_arena_new<data_matrix_times_var_vector_leaf>(X, v, nico_capacity_for(R)));

}

inline chunked_vector nico_multiply(const Eigen::Matrix<double, -1, -1>& X, const Eigen::Matrix<var, -1, 1>& v) {

      return nico_data_matrix_times_var_vector(X, v);

}

template <typename F, typename A, typename B>
inline chunked_vector nico_binary(const char* name, const A& a, const B& b) {

      const int Ra = nico_rows_of(a);
      const int Rb = nico_rows_of(b);
      if (Ra >= 0 && Rb >= 0) stan::math::check_size_match(name, "Rows of a", Ra, "Rows of b", Rb);
      const int R = Ra >= 0 ? Ra : Rb;
      const int capacity = nico_capacity_for(R);
      node* na = nico_as_node(a, R, capacity);
      node* nb = nico_as_node(b, R, capacity);
      return nico_make_chunked(nico_arena_new<binary_node<F>>(na, nb));

}

template <typename A, typename B>
inline chunked_vector nico_add(const A& a, const B& b) { return nico_binary<op_add>("add", a, b); }
template <typename A, typename B>
inline chunked_vector nico_subtract(const A& a, const B& b) { return nico_binary<op_subtract>("subtract", a, b); }
template <typename A, typename B>
inline chunked_vector nico_elt_multiply(const A& a, const B& b) {
      return nico_binary<op_multiply>("elt_multiply", a, b);
}
template <typename A, typename B>
inline chunked_vector nico_divide(const A& a, const B& b) { return nico_binary<op_divide>("divide", a, b); }

template <typename F, typename A>
inline chunked_vector nico_unary(const A& a) {

      const int R = nico_rows_of(a);
      return nico_make_chunked(nico_arena_new<unary_node<F>>(nico_as_node(a, R, nico_capacity_for(R))));

}

template <typename A> inline chunked_vector nico_square(const A& a) { return nico_unary<op_square>(a); }
template <typename A> inline chunked_vector nico_log1p(const A& a) { return nico_unary<op_log1p>(a); }
template <typename A> inline chunked_vector nico_log1m(const A& a) { return nico_unary<op_log1m>(a); }
template <typename A> inline chunked_vector nico_exp(const A& a) { return nico_unary<op_exp>(a); }
template <typename A> inline chunked_vector nico_expm1(const A& a) { return nico_unary<op_expm1>(a); }
template <typename A> inline chunked_vector nico_log(const A& a) { return nico_unary<op_log>(a); }
template <typename A> inline chunked_vector nico_sqrt(const A& a) { return nico_unary<op_sqrt>(a); }
template <typename A> inline chunked_vector nico_inv_logit(const A& a) { return nico_unary<op_inv_logit>(a); }
template <typename A>
inline chunked_vector nico_log_inv_logit(const A& a) { return nico_unary<op_log_inv_logit>(a); }
template <typename A> inline chunked_vector nico_log1p_exp(const A& a) { return nico_unary<op_log1p_exp>(a); }
template <typename A> inline chunked_vector nico_lgamma(const A& a) { return nico_unary<op_lgamma>(a); }
template <typename A> inline chunked_vector nico_minus(const A& a) { return nico_unary<op_minus>(a); }

////
//// ---- The hooks' bodies: what a patched Stan Math function returns when auto-chunking takes the call ---------
////
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_add, A, B>::apply(const X& a, const Y& b) {

      if constexpr (binary_takes_over_v<A, B>) {
            return ::nico::chunked_var::nico_add(a, b);
      } else {
            return hook_of_matrix_forms<tag_add, A, B>::apply(a, b);
      }

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_subtract, A, B>::apply(const X& a, const Y& b) {

      if constexpr (binary_takes_over_v<A, B>) {
            return ::nico::chunked_var::nico_subtract(a, b);
      } else {
            return hook_of_matrix_forms<tag_subtract, A, B>::apply(a, b);
      }

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_elt_multiply, A, B>::apply(const X& a, const Y& b) {

      if constexpr (binary_takes_over_v<A, B>) {
            return ::nico::chunked_var::nico_elt_multiply(a, b);
      } else {
            return hook_of_matrix_forms<tag_elt_multiply, A, B>::apply(a, b);
      }

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_elt_divide, A, B>::apply(const X& a, const Y& b) {

      if constexpr (binary_takes_over_v<A, B>) {
            return ::nico::chunked_var::nico_divide(a, b);
      } else {
            return hook_of_matrix_forms<tag_elt_divide, A, B>::apply(a, b);
      }

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_divide, A, B>::apply(const X& a, const Y& b) {

      if constexpr (binary_takes_over_v<A, B>) {
            return ::nico::chunked_var::nico_divide(a, b);
      } else {
            return hook_of_matrix_forms<tag_divide, A, B>::apply(a, b);
      }

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_multiply, A, B>::apply(const X& a, const Y& b) {

      if constexpr (hook<tag_multiply, A, B>::scalar_times_rows) {
            return ::nico::chunked_var::nico_elt_multiply(a, b);
      } else if constexpr (hook<tag_multiply, A, B>::row_vector_times_rows) {
            return ::nico::chunked_var::nico_dot_product(a.transpose(), b);
      } else {
            return hook_of_matrix_forms<tag_multiply, A, B>::apply(a, b);
      }

}
template <typename A>
template <typename X>
auto hook<tag_minus, A>::apply(const X& a) {

      if constexpr (is_row_operand_v<A>) {
            return ::nico::chunked_var::nico_minus(a);
      } else {
            return hook_of_matrix_forms<tag_minus, A>::apply(a);
      }

}
template <typename A>
template <typename X>
auto hook<tag_sum, A>::apply(const X& a) {

      if constexpr (is_chunked_v<A>) {
            return ::nico::chunked_var::nico_sum(a);
      } else {
            return hook_of_matrix_forms<tag_sum, A>::apply(a);
      }

}

template <typename F, typename T>
template <typename X>
auto unary_hook<F, T>::apply(const X& a) {

      if constexpr (!std::is_void<typename op_of<F>::type>::value && is_row_operand_v<T>) {
            return nico_unary<typename op_of<F>::type>(a);
      } else {
            return unary_hook_of_matrix_forms<F, T>::apply(a);
      }

}

template <typename K, typename T>
template <typename X>
auto kernel_hook<K, T>::apply(const X& a) { return nico_unary<K>(a); }

}  // namespace chunked_var
}  // namespace nico
#include <NicoStan/auto_chunking_in_var/nodes_densities.hpp>
#include <NicoStan/auto_chunking_in_var/nodes_gathers.hpp>
#include <NicoStan/auto_chunking_in_var/nodes_reductions.hpp>
#include <NicoStan/auto_chunking_in_var/nodes_matrix_forms.hpp>
#include <NicoStan/auto_chunking_in_var/nodes_nico_kernels.hpp>

////
//// ---- N and N_chunks of the process, set by NicoStan before each phase while no chain runs -------------------
////
extern "C" __attribute__((visibility("default"), weak)) void nico_chunked_var_set(int* N, int* N_chunks) {

      nico::chunked_var::nico_settings().N = *N;
      nico::chunked_var::nico_settings().N_chunks = *N_chunks;

}
