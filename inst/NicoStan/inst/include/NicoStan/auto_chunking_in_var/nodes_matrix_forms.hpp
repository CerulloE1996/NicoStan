#pragma once
////
//// ---- Nodes of the matrix forms ------------------------------------------------------------------------------
////
//// An R x K matrix is held chunk by chunk: the n rows of a chunk, every column, as one n x K block
//// (column-major, leading dimension n) in each node's workspace. The chunks are the R rows' own pieces, as for
//// vectors. A product whose right operand has chunk_size rows or more (the R rows on the RIGHT) runs exactly as
//// Stan Math runs it: Stan Math's own code, copied, and its result handed on as it is.
////
namespace nico {
namespace chunked_var {

////
//// ---- The chunk size of the process: ceiling(N / N_chunks); none at N_chunks = 1 -----------------------------
////
inline int nico_chunk_size_of_N() {

      const settings_t& s = nico_settings();
      if (s.N_chunks <= 1 || s.N <= 0) return std::numeric_limits<int>::max();
      return (s.N + s.N_chunks - 1) / s.N_chunks;

}

using matrix_d_map = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
using strided_matrix_d_map = Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>;

inline int nico_at_least_one(int K) {

      return K > 0 ? K : 1;

}

////
//// ---- Matrix leaves ------------------------------------------------------------------------------------------
////
//// an R x K matrix of var: partials written into the chunk's own rows of every column
struct var_matrix_leaf : public leaf {

      int K_;

      var_matrix_leaf(const Eigen::Matrix<var, -1, -1>& x, int rows_capacity)
          : leaf(static_cast<int>(x.rows()), rows_capacity * nico_at_least_one(static_cast<int>(x.cols())),
                 static_cast<int>(x.size()), true),
            K_(static_cast<int>(x.cols())) {

            Eigen::Map<Eigen::Matrix<vari*, -1, -1>>(varis_, R_, K_) = x.vi();

      }
      void forward(int b, int n) override {

            for (int j = 0; j < K_; ++j) {
                  vari** column = varis_ + static_cast<std::ptrdiff_t>(j) * R_ + b;
                  double* out = val_ + static_cast<std::ptrdiff_t>(j) * n;
                  for (int k = 0; k < n; ++k) out[k] = column[k]->val_;
            }

      }
      void backward(int b, int n) override {

            for (int j = 0; j < K_; ++j) {
                  double* g = grad_ + static_cast<std::ptrdiff_t>(j) * n;
                  if (partials_ != nullptr) {
                        vector_d_map(partials_ + static_cast<std::ptrdiff_t>(j) * R_ + b, n)
                              += vector_d_map(g, n);
                  } else {
                        vari** column = varis_ + static_cast<std::ptrdiff_t>(j) * R_ + b;
                        for (int k = 0; k < n; ++k) column[k]->adj_ += g[k];
                  }
            }

      }

};

//// an R x K matrix of data (copied onto the arena, so it outlives stanc's temporaries); rows_capacity 0 when a
//// product reads it in place
struct data_matrix_leaf : public leaf {

      double* x_;
      int K_;

      data_matrix_leaf(const Eigen::Matrix<double, -1, -1>& x, int rows_capacity)
          : leaf(static_cast<int>(x.rows()), rows_capacity * nico_at_least_one(static_cast<int>(x.cols())), 0,
                 false),
            x_(nico_arena_array<double>(static_cast<int>(x.size()))), K_(static_cast<int>(x.cols())) {

            matrix_d_map(x_, R_, K_) = x;

      }
      void forward(int b, int n) override {

            matrix_d_map(val_, n, K_) = matrix_d_map(x_, R_, K_).middleRows(b, n);

      }
      void backward(int b, int n) override {}

};

//// a scalar var broadcast over an R x K matrix (small: one accumulator)
struct var_scalar_matrix_leaf : public leaf {

      int K_;

      var_scalar_matrix_leaf(const var& x, int R, int K, int rows_capacity)
          : leaf(R, rows_capacity * nico_at_least_one(K), 1, false), K_(K) {

            varis_[0] = x.vi_;

      }
      void forward(int b, int n) override {

            vector_d_map(val_, n * K_).setConstant(varis_[0]->val_);

      }
      void backward(int b, int n) override {

            partials_[0] += vector_d_map(grad_, n * K_).sum();

      }

};

//// a scalar of data broadcast over an R x K matrix
struct data_scalar_matrix_leaf : public leaf {

      double x_;
      int K_;

      data_scalar_matrix_leaf(double x, int R, int K, int rows_capacity)
          : leaf(R, rows_capacity * nico_at_least_one(K), 0, false), x_(x), K_(K) {}
      void forward(int b, int n) override {

            vector_d_map(val_, n * K_).setConstant(x_);

      }
      void backward(int b, int n) override {}

};

////
//// ---- Elementwise nodes of R x K matrices: the row-wise functions of chunked_var.hpp over the n x K block ----
////
template <typename F>
struct matrix_unary_node : public node {

      node* x_;
      int K_;

      matrix_unary_node(node* x, int K, int rows_capacity)
          : node(x->R_, rows_capacity * nico_at_least_one(K)), x_(x), K_(K) {}
      void forward(int b, int n) override {

            x_->forward(b, n);
            const int m = n * K_;
            if constexpr (has_chunk_kernel<F>::value) {
                  F::value(x_->val_, val_, m);
            } else {
                  for (int k = 0; k < m; ++k) val_[k] = F::f(x_->val_[k]);
            }

      }
      void backward(int b, int n) override {

            const int m = n * K_;
            if constexpr (has_chunk_kernel<F>::value) {
                  F::derivative(x_->val_, val_, grad_, x_->grad_, m);
            } else {
                  for (int k = 0; k < m; ++k) x_->grad_[k] = grad_[k] * F::df(x_->val_[k], val_[k]);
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
struct matrix_binary_node : public node {

      node* a_;
      node* b_;
      int K_;

      matrix_binary_node(node* a, node* b, int K, int rows_capacity)
          : node(a->R_, rows_capacity * nico_at_least_one(K)), a_(a), b_(b), K_(K) {}
      void forward(int b, int n) override {

            a_->forward(b, n);
            if (b_ != a_) b_->forward(b, n);
            const int m = n * K_;
            for (int k = 0; k < m; ++k) val_[k] = F::f(a_->val_[k], b_->val_[k]);

      }
      void backward(int b, int n) override {

            const int m = n * K_;
            for (int k = 0; k < m; ++k) a_->grad_[k] = grad_[k] * F::da(a_->val_[k], b_->val_[k], val_[k]);
            a_->backward(b, n);
            for (int k = 0; k < m; ++k) b_->grad_[k] = grad_[k] * F::db(a_->val_[k], b_->val_[k], val_[k]);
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
//// ---- Products with the R rows on the left: the chunk's rows of A times the small right operand --------------
////
//// A (R x K) times v (K): A is a node, or data read in place (A_data_); v is a node of K rows, forwarded whole
struct matrix_times_vector_node : public node {

      node* A_;
      const double* A_data_;
      int K_;
      node* v_;
      bool A_has_var_;
      bool v_has_var_;

      matrix_times_vector_node(node* A, const double* A_data, int R, int K, node* v, bool A_has_var,
                               bool v_has_var, int rows_capacity)
          : node(R, rows_capacity), A_(A), A_data_(A_data), K_(K), v_(v), A_has_var_(A_has_var),
            v_has_var_(v_has_var) {}
      void forward(int b, int n) override {

            v_->forward(0, K_);
            const vector_d_map v(v_->val_, K_);
            if (A_data_ != nullptr) {
                  const strided_matrix_d_map A(A_data_ + b, n, K_, Eigen::OuterStride<>(R_));
                  vector_d_map(val_, n).noalias() = A * v;
            } else {
                  A_->forward(b, n);
                  vector_d_map(val_, n).noalias() = matrix_d_map(A_->val_, n, K_) * v;
            }

      }
      void backward(int b, int n) override {

            const vector_d_map g(grad_, n);
            if (v_has_var_) {
                  if (A_data_ != nullptr) {
                        const strided_matrix_d_map A(A_data_ + b, n, K_, Eigen::OuterStride<>(R_));
                        vector_d_map(v_->grad_, K_).noalias() = A.transpose() * g;
                  } else {
                        vector_d_map(v_->grad_, K_).noalias() = matrix_d_map(A_->val_, n, K_).transpose() * g;
                  }
                  v_->backward(0, K_);
            }
            if (A_has_var_) {
                  matrix_d_map(A_->grad_, n, K_).noalias() = g * vector_d_map(v_->val_, K_).transpose();
                  A_->backward(b, n);
            }

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            if (A_ != nullptr) A_->collect_leaves(leaves);
            v_->collect_leaves(leaves);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (!first_visit(walk)) return;
            nodes.push_back(this);
            if (A_ != nullptr) A_->collect_nodes(nodes, walk);
            v_->collect_nodes(nodes, walk);

      }

};

//// A (R x K) times B (K x J): the result is R x J (n x J per chunk); B is a node of K rows, forwarded whole
struct matrix_times_matrix_node : public node {

      node* A_;
      const double* A_data_;
      int K_;
      int J_;
      node* B_;
      bool A_has_var_;
      bool B_has_var_;

      matrix_times_matrix_node(node* A, const double* A_data, int R, int K, node* B, int J, bool A_has_var,
                               bool B_has_var, int rows_capacity)
          : node(R, rows_capacity * nico_at_least_one(J)), A_(A), A_data_(A_data), K_(K), J_(J), B_(B),
            A_has_var_(A_has_var), B_has_var_(B_has_var) {}
      void forward(int b, int n) override {

            B_->forward(0, K_);
            const matrix_d_map B(B_->val_, K_, J_);
            if (A_data_ != nullptr) {
                  const strided_matrix_d_map A(A_data_ + b, n, K_, Eigen::OuterStride<>(R_));
                  matrix_d_map(val_, n, J_).noalias() = A * B;
            } else {
                  A_->forward(b, n);
                  matrix_d_map(val_, n, J_).noalias() = matrix_d_map(A_->val_, n, K_) * B;
            }

      }
      void backward(int b, int n) override {

            const matrix_d_map G(grad_, n, J_);
            if (B_has_var_) {
                  if (A_data_ != nullptr) {
                        const strided_matrix_d_map A(A_data_ + b, n, K_, Eigen::OuterStride<>(R_));
                        matrix_d_map(B_->grad_, K_, J_).noalias() = A.transpose() * G;
                  } else {
                        matrix_d_map(B_->grad_, K_, J_).noalias() = matrix_d_map(A_->val_, n, K_).transpose()
                                                                    * G;
                  }
                  B_->backward(0, K_);
            }
            if (A_has_var_) {
                  matrix_d_map(A_->grad_, n, K_).noalias() = G * matrix_d_map(B_->val_, K_, J_).transpose();
                  A_->backward(b, n);
            }

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            if (A_ != nullptr) A_->collect_leaves(leaves);
            B_->collect_leaves(leaves);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (!first_visit(walk)) return;
            nodes.push_back(this);
            if (A_ != nullptr) A_->collect_nodes(nodes, walk);
            B_->collect_nodes(nodes, walk);

      }

};

//// rows_dot_product(A, B) of two R x K matrices: row i is the dot product of row i of A and row i of B
struct rows_dot_product_node : public node {

      node* a_;
      node* b_;
      int K_;

      rows_dot_product_node(node* a, node* b, int K, int rows_capacity)
          : node(a->R_, rows_capacity), a_(a), b_(b), K_(K) {}
      void forward(int b, int n) override {

            a_->forward(b, n);
            if (b_ != a_) b_->forward(b, n);
            vector_d_map(val_, n) = matrix_d_map(a_->val_, n, K_).cwiseProduct(matrix_d_map(b_->val_, n, K_))
                                                                .rowwise().sum();

      }
      void backward(int b, int n) override {

            const vector_d_map g(grad_, n);
            matrix_d_map(a_->grad_, n, K_).noalias() = g.asDiagonal() * matrix_d_map(b_->val_, n, K_);
            a_->backward(b, n);
            matrix_d_map(b_->grad_, n, K_).noalias() = g.asDiagonal() * matrix_d_map(a_->val_, n, K_);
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

//// diag_pre_multiply(v, M): v of the R rows, M R x K; row i of the result is v[i] times row i of M
struct diag_pre_multiply_node : public node {

      node* v_;
      node* M_;
      int K_;

      diag_pre_multiply_node(node* v, node* M, int K, int rows_capacity)
          : node(M->R_, rows_capacity * nico_at_least_one(K)), v_(v), M_(M), K_(K) {}
      void forward(int b, int n) override {

            v_->forward(b, n);
            M_->forward(b, n);
            matrix_d_map(val_, n, K_).noalias() = vector_d_map(v_->val_, n).asDiagonal()
                                                  * matrix_d_map(M_->val_, n, K_);

      }
      void backward(int b, int n) override {

            const matrix_d_map G(grad_, n, K_);
            vector_d_map(v_->grad_, n) = matrix_d_map(M_->val_, n, K_).cwiseProduct(G).rowwise().sum();
            v_->backward(b, n);
            matrix_d_map(M_->grad_, n, K_).noalias() = vector_d_map(v_->val_, n).asDiagonal() * G;
            M_->backward(b, n);

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            v_->collect_leaves(leaves);
            M_->collect_leaves(leaves);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (!first_visit(walk)) return;
            nodes.push_back(this);
            v_->collect_nodes(nodes, walk);
            M_->collect_nodes(nodes, walk);

      }

};

//// diag_post_multiply(M, v): M R x K, v small (K values, forwarded whole); column j of the result is M's
//// column j times v[j]
struct diag_post_multiply_node : public node {

      node* M_;
      node* v_;
      int K_;

      diag_post_multiply_node(node* M, node* v, int K, int rows_capacity)
          : node(M->R_, rows_capacity * nico_at_least_one(K)), M_(M), v_(v), K_(K) {}
      void forward(int b, int n) override {

            v_->forward(0, K_);
            M_->forward(b, n);
            matrix_d_map(val_, n, K_).noalias() = matrix_d_map(M_->val_, n, K_)
                                                  * vector_d_map(v_->val_, K_).asDiagonal();

      }
      void backward(int b, int n) override {

            const matrix_d_map G(grad_, n, K_);
            vector_d_map(v_->grad_, K_) = matrix_d_map(M_->val_, n, K_).cwiseProduct(G).colwise().sum()
                                                                              .transpose();
            v_->backward(0, K_);
            matrix_d_map(M_->grad_, n, K_).noalias() = G * vector_d_map(v_->val_, K_).asDiagonal();
            M_->backward(b, n);

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            M_->collect_leaves(leaves);
            v_->collect_leaves(leaves);

      }
      void collect_nodes(std::vector<node*>& nodes, std::uint64_t walk) override {

            if (!first_visit(walk)) return;
            nodes.push_back(this);
            M_->collect_nodes(nodes, walk);
            v_->collect_nodes(nodes, walk);

      }

};

////
//// ---- The deferred matrix expression: a genuine Eigen expression of var, R x K -------------------------------
////
struct chunked_matrix_state {

      node* root;
      int R;
      int K;
      pieces_t pieces;
      vari** elements;

};

inline void nico_materialise_matrix(chunked_matrix_state* s);

struct chunked_matrix_functor {

      using is_nico_chunked_matrix = void;
      chunked_matrix_state* s_;

      var operator()(Eigen::Index i) const {

            if (s_->elements == nullptr) nico_materialise_matrix(s_);
            return var(s_->elements[i]);

      }
      var operator()(Eigen::Index i, Eigen::Index j) const {

            return (*this)(i + j * static_cast<Eigen::Index>(s_->R));

      }

};

}  // namespace chunked_var
}  // namespace nico

namespace Eigen {
namespace internal {

template <>
struct functor_traits<nico::chunked_var::chunked_matrix_functor> {

      enum { Cost = 10, PacketAccess = false, IsRepeatable = true };

};

template <>
struct functor_has_linear_access<nico::chunked_var::chunked_matrix_functor> {

      enum { ret = 1 };

};

}  // namespace internal
}  // namespace Eigen

namespace nico {
namespace chunked_var {

using chunked_matrix = Eigen::CwiseNullaryOp<chunked_matrix_functor, Eigen::Matrix<var, -1, -1>>;

inline chunked_matrix nico_make_chunked_matrix(node* root, int K) {

      chunked_matrix_state* s = nico_arena_new<chunked_matrix_state>();
      s->root = root;
      s->R = root->R_;
      s->K = K;
      s->pieces = nico_pieces_of(root->R_);
      s->elements = nullptr;
      return chunked_matrix(root->R_, K, chunked_matrix_functor{s});

}

////
//// ---- The element node of a matrix expression read element by element (any reader the table does not know) ---
////
struct matrix_element_node : public vari {

      chunked_matrix_state* s_;
      leaf** leaves_;
      int n_leaves_;

      matrix_element_node(chunked_matrix_state* s, leaf** leaves, int n_leaves)
          : vari(0.0), s_(s), leaves_(leaves), n_leaves_(n_leaves) {}
      void chain() override {

            //// (only the leaves that hold a partials array zero it and add it; the lazy ones add straight away)
            for (int l = 0; l < n_leaves_; ++l) {
                  if (leaves_[l]->partials_ != nullptr) leaves_[l]->zero_partials();
            }
            node* root = s_->root;
            const nico_workspace_scope workspace(root);
            const int R = s_->R;
            const int K = s_->K;
            for (int c = 0; c < s_->pieces.n_pieces; ++c) {
                  const int b = s_->pieces.begin[c];
                  const int n = s_->pieces.size[c];
                  bool all_zero = true;
                  for (int j = 0; j < K; ++j) {
                        for (int k = 0; k < n; ++k) {
                              const double adj = s_->elements[static_cast<std::ptrdiff_t>(j) * R + b + k]->adj_;
                              root->grad_[static_cast<std::ptrdiff_t>(j) * n + k] = adj;
                              if (adj != 0.0) all_zero = false;
                        }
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

inline void nico_materialise_matrix(chunked_matrix_state* s) {

      std::vector<leaf*> leaves;
      s->root->collect_leaves(leaves);
      leaf** leaf_array = nico_arena_array<leaf*>(static_cast<int>(leaves.size()));
      for (size_t l = 0; l < leaves.size(); ++l) leaf_array[l] = leaves[l];
      new matrix_element_node(s, leaf_array, static_cast<int>(leaves.size()));
      s->elements = nico_arena_array<vari*>(s->R * s->K);
      const nico_workspace_scope workspace(s->root);
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            s->root->forward(b, n);
            for (int j = 0; j < s->K; ++j) {
                  for (int k = 0; k < n; ++k) {
                        s->elements[static_cast<std::ptrdiff_t>(j) * s->R + b + k]
                              = new vari(s->root->val_[static_cast<std::ptrdiff_t>(j) * n + k], false);
                  }
            }
      }

}

////
//// ---- Closing nodes: sum of a matrix expression (one scalar node) and its column sums (K values) -------------
////
inline var nico_sum_of_matrix(const chunked_matrix& x) {

      chunked_matrix_state* s = x.functor().s_;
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
            total += vector_d_map(root->val_, n * s->K).sum();
            vector_d_map(root->grad_, n * s->K).setOnes();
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

//// K sums over the R rows of an R x K expression: K values, each with its own adjoint; the backward is one chunk
//// loop after every consumer has added its adjoints (pushed before them, as the element node)
struct column_sums_node : public vari {

      node* root_;
      int K_;
      pieces_t pieces_;
      leaf** leaves_;
      int n_leaves_;
      vari** outputs_;

      column_sums_node(node* root, int K, pieces_t pieces, leaf** leaves, int n_leaves)
          : vari(0.0), root_(root), K_(K), pieces_(pieces), leaves_(leaves), n_leaves_(n_leaves),
            outputs_(nico_arena_array<vari*>(K)) {}
      void chain() override {

            bool all_zero = true;
            for (int j = 0; j < K_; ++j) if (outputs_[j]->adj_ != 0.0) all_zero = false;
            if (all_zero) return;
            for (int l = 0; l < n_leaves_; ++l) leaves_[l]->zero_partials();
            const nico_workspace_scope workspace(root_);
            for (int c = 0; c < pieces_.n_pieces; ++c) {
                  const int b = pieces_.begin[c];
                  const int n = pieces_.size[c];
                  for (int j = 0; j < K_; ++j) {
                        vector_d_map(root_->grad_ + static_cast<std::ptrdiff_t>(j) * n, n)
                              .setConstant(outputs_[j]->adj_);
                  }
                  root_->forward(b, n);
                  root_->backward(b, n);
            }
            for (int l = 0; l < n_leaves_; ++l) {
                  if (leaves_[l]->partials_ != nullptr) leaves_[l]->add_to_adjoints(1.0, leaves_[l]->partials_);
            }

      }

};

inline Eigen::Matrix<var, 1, -1> nico_column_sums(node* root, int K) {

      std::vector<leaf*> leaves;
      root->collect_leaves(leaves);
      for (leaf* l : leaves) l->ensure_partials();
      leaf** leaf_array = nico_arena_array<leaf*>(static_cast<int>(leaves.size()));
      for (size_t l = 0; l < leaves.size(); ++l) leaf_array[l] = leaves[l];
      const pieces_t pieces = nico_pieces_of(root->R_);
      column_sums_node* driver = new column_sums_node(root, K, pieces, leaf_array,
                                                      static_cast<int>(leaves.size()));
      const nico_workspace_scope workspace(root);
      Eigen::Matrix<double, -1, 1> totals = Eigen::Matrix<double, -1, 1>::Zero(K);
      for (int c = 0; c < pieces.n_pieces; ++c) {
            const int b = pieces.begin[c];
            const int n = pieces.size[c];
            root->forward(b, n);
            totals += matrix_d_map(root->val_, n, K).colwise().sum().transpose();
      }
      Eigen::Matrix<var, 1, -1> out(K);
      for (int j = 0; j < K; ++j) {
            driver->outputs_[j] = new vari(totals(j), false);
            out(j) = var(driver->outputs_[j]);
      }
      return out;

}

////
//// ---- A result of Stan Math's own code handed on as an expression, its elements already Stan's own varis -----
////
template <typename T>
inline chunked_vector nico_chunked_vector_of_stan_result(const T& result) {

      const Eigen::Matrix<var, -1, 1> r = result;
      const int R = static_cast<int>(r.size());
      chunked_state* s = nico_arena_new<chunked_state>();
      s->root = nico_arena_new<var_vector_leaf>(r, nico_capacity_for(R));
      s->R = R;
      s->pieces = nico_pieces_of(R);
      s->elements = nico_arena_array<vari*>(R);
      Eigen::Map<Eigen::Matrix<vari*, -1, 1>>(s->elements, R) = r.vi();
      return chunked_vector(R, 1, chunked_functor{s});

}

template <typename T>
inline chunked_matrix nico_chunked_matrix_of_stan_result(const T& result) {

      const Eigen::Matrix<var, -1, -1> r = result;
      const int R = static_cast<int>(r.rows());
      const int K = static_cast<int>(r.cols());
      chunked_matrix_state* s = nico_arena_new<chunked_matrix_state>();
      s->root = nico_arena_new<var_matrix_leaf>(r, nico_capacity_for(R));
      s->R = R;
      s->K = K;
      s->pieces = nico_pieces_of(R);
      s->elements = nico_arena_array<vari*>(R * K);
      Eigen::Map<Eigen::Matrix<vari*, -1, -1>>(s->elements, R, K) = r.vi();
      return chunked_matrix(R, K, chunked_matrix_functor{s});

}

////
//// ---- Stan Math's own code, copied (rev/fun/multiply.hpp:29-74, rev/fun/diag_post_multiply.hpp:27-61) -------
////
template <typename TA, typename TB>
inline auto nico_multiply_as_Stan_Math(const TA& A, const TB& B) {

      using stan::arena_t;
      constexpr int cols = std::decay_t<TB>::ColsAtCompileTime == 1 ? 1 : -1;
      using result_t = Eigen::Matrix<var, -1, cols>;
      constexpr bool A_var = nico_has_var_scalar<TA>();
      constexpr bool B_var = nico_has_var_scalar<TB>();
      if constexpr (A_var && B_var) {
            arena_t<Eigen::Matrix<var, -1, -1>> arena_A = A;
            arena_t<Eigen::Matrix<var, -1, cols>> arena_B = B;
            auto arena_A_val = stan::math::to_arena(arena_A.val());
            auto arena_B_val = stan::math::to_arena(arena_B.val());
            arena_t<result_t> res = arena_A_val * arena_B_val;
            stan::math::reverse_pass_callback([arena_A, arena_B, arena_A_val, arena_B_val, res]() mutable {

                  auto res_adj = res.adj().eval();
                  arena_A.adj() += res_adj * arena_B_val.transpose();
                  arena_B.adj() += arena_A_val.transpose() * res_adj;

            });
            return res;
      } else if constexpr (B_var) {
            arena_t<Eigen::Matrix<double, -1, -1>> arena_A = stan::math::value_of(A);
            arena_t<Eigen::Matrix<var, -1, cols>> arena_B = B;
            arena_t<result_t> res = arena_A * arena_B.val_op();
            stan::math::reverse_pass_callback([arena_B, arena_A, res]() mutable {

                  arena_B.adj() += arena_A.transpose() * res.adj_op();

            });
            return res;
      } else {
            arena_t<Eigen::Matrix<var, -1, -1>> arena_A = A;
            arena_t<Eigen::Matrix<double, -1, cols>> arena_B = stan::math::value_of(B);
            arena_t<result_t> res = arena_A.val_op() * arena_B;
            stan::math::reverse_pass_callback([arena_A, arena_B, res]() mutable {

                  arena_A.adj() += res.adj_op() * arena_B.transpose();

            });
            return res;
      }

}

template <typename TM, typename TV>
inline auto nico_diag_post_multiply_as_Stan_Math(const TM& m1, const TV& m2) {

      using stan::arena_t;
      using result_t = Eigen::Matrix<var, -1, -1>;
      constexpr bool M_var = nico_has_var_scalar<TM>();
      constexpr bool V_var = nico_has_var_scalar<TV>();
      if constexpr (M_var && V_var) {
            arena_t<Eigen::Matrix<var, -1, -1>> arena_m1 = m1;
            arena_t<Eigen::Matrix<var, -1, 1>> arena_m2 = m2;
            arena_t<result_t> ret(arena_m1.val() * arena_m2.val().asDiagonal());
            stan::math::reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {

                  arena_m2.adj() += arena_m1.val().cwiseProduct(ret.adj()).colwise().sum();
                  arena_m1.adj() += ret.adj() * arena_m2.val().asDiagonal();

            });
            return ret;
      } else if constexpr (M_var) {
            arena_t<Eigen::Matrix<var, -1, -1>> arena_m1 = m1;
            arena_t<Eigen::Matrix<double, -1, 1>> arena_m2 = stan::math::value_of(m2);
            arena_t<result_t> ret(arena_m1.val() * arena_m2.asDiagonal());
            stan::math::reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {

                  arena_m1.adj() += ret.adj() * arena_m2.val().asDiagonal();

            });
            return ret;
      } else {
            arena_t<Eigen::Matrix<double, -1, -1>> arena_m1 = stan::math::value_of(m1);
            arena_t<Eigen::Matrix<var, -1, 1>> arena_m2 = m2;
            arena_t<result_t> ret(arena_m1 * arena_m2.val().asDiagonal());
            stan::math::reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {

                  arena_m2.adj() += arena_m1.val().cwiseProduct(ret.adj()).colwise().sum();

            });
            return ret;
      }

}

////
//// ---- Operands as matrix nodes -------------------------------------------------------------------------------
////
template <typename T>
inline int nico_rows_of_operand(const T& x) {

      if constexpr (is_scalar_operand_v<T>) {
            return -1;
      } else {
            return static_cast<int>(x.rows());
      }

}

template <typename T>
inline int nico_cols_of_operand(const T& x) {

      if constexpr (is_scalar_operand_v<T>) {
            return -1;
      } else {
            return static_cast<int>(x.cols());
      }

}

template <typename T>
constexpr bool nico_operand_has_var() {

      return is_var_scalar_v<T> || nico_has_var_scalar<T>();

}

//// a matrix, a column vector or a scalar as a node of R rows and K columns; deferred expressions as they are
template <typename T>
inline node* nico_as_matrix_node(const T& x, int R, int K, int rows_capacity) {

      using D = std::decay_t<T>;
      if constexpr (is_chunked_matrix_v<D>) {
            return x.functor().s_->root;
      } else if constexpr (is_chunked_v<D>) {
            return x.functor().s_->root;
      } else if constexpr (std::is_same<D, var>::value) {
            return nico_arena_new<var_scalar_matrix_leaf>(x, R, K, rows_capacity);
      } else if constexpr (std::is_arithmetic<D>::value) {
            return nico_arena_new<data_scalar_matrix_leaf>(static_cast<double>(x), R, K, rows_capacity);
      } else if constexpr (nico_has_var_scalar<D>()) {
            const Eigen::Matrix<var, -1, -1> x_plain = x;
            return nico_arena_new<var_matrix_leaf>(x_plain, rows_capacity);
      } else {
            const Eigen::Matrix<double, -1, -1> x_plain = x;
            return nico_arena_new<data_matrix_leaf>(x_plain, rows_capacity);
      }

}

////
//// ---- The functions that build the matrix expressions --------------------------------------------------------
////
template <typename F, typename A, typename B>
inline chunked_matrix nico_matrix_binary(const char* name, const A& a, const B& b) {

      const int Ra = nico_rows_of_operand(a);
      const int Rb = nico_rows_of_operand(b);
      const int Ka = nico_cols_of_operand(a);
      const int Kb = nico_cols_of_operand(b);
      if (Ra >= 0 && Rb >= 0) {
            stan::math::check_size_match(name, "Rows of a", Ra, "Rows of b", Rb);
            stan::math::check_size_match(name, "Columns of a", Ka, "Columns of b", Kb);
      }
      const int R = Ra >= 0 ? Ra : Rb;
      const int K = Ra >= 0 ? Ka : Kb;
      const int rows_capacity = nico_capacity_for(R);
      node* na = nico_as_matrix_node(a, R, K, rows_capacity);
      node* nb = nico_as_matrix_node(b, R, K, rows_capacity);
      return nico_make_chunked_matrix(nico_arena_new<matrix_binary_node<F>>(na, nb, K, rows_capacity), K);

}

template <typename F, typename A>
inline chunked_matrix nico_matrix_unary(const A& a) {

      const int R = static_cast<int>(a.rows());
      const int K = static_cast<int>(a.cols());
      const int rows_capacity = nico_capacity_for(R);
      node* na = nico_as_matrix_node(a, R, K, rows_capacity);
      return nico_make_chunked_matrix(nico_arena_new<matrix_unary_node<F>>(na, K, rows_capacity), K);

}

//// the left operand of a product: a node, or a data matrix read in place (A_data)
template <typename TA>
inline node* nico_left_operand_of_product(const TA& A, int R, int K, int rows_capacity, const double*& A_data) {

      A_data = nullptr;
      if constexpr (is_chunked_matrix_v<TA> || nico_has_var_scalar<TA>()) {
            return nico_as_matrix_node(A, R, K, rows_capacity);
      } else {
            const Eigen::Matrix<double, -1, -1> A_plain = A;
            data_matrix_leaf* leaf_of_A = nico_arena_new<data_matrix_leaf>(A_plain, 0);
            A_data = leaf_of_A->x_;
            return leaf_of_A;
      }

}

//// A (R x K) times B (K x 1 or K x J): the chunk's rows of A times the whole of B when B has fewer than
//// chunk_size rows; otherwise (the R rows on the right) Stan Math's own product
template <typename TA, typename TB>
inline auto nico_matrix_product(const TA& A, const TB& B) {

      stan::math::check_multiplicable("multiply", "A", A, "B", B);
      constexpr bool vector_result = std::decay_t<TB>::ColsAtCompileTime == 1;
      const int R = static_cast<int>(A.rows());
      const int K = static_cast<int>(A.cols());
      const int J = static_cast<int>(B.cols());
      constexpr bool A_has_var = is_chunked_matrix_v<TA> || nico_has_var_scalar<TA>();
      constexpr bool B_has_var = is_chunked_v<TB> || is_chunked_matrix_v<TB> || nico_has_var_scalar<TB>();
      if constexpr (vector_result) {
            if (K >= nico_chunk_size_of_N()) {
                  return nico_chunked_vector_of_stan_result(nico_multiply_as_Stan_Math(A, B));
            }
            const int rows_capacity = nico_capacity_for(R);
            const double* A_data = nullptr;
            node* nA = nico_left_operand_of_product(A, R, K, rows_capacity, A_data);
            node* nv = nico_as_node(B, K, nico_capacity_for(K));
            return nico_make_chunked(nico_arena_new<matrix_times_vector_node>(nA, A_data, R, K, nv, A_has_var,
                                                                              B_has_var, rows_capacity));
      } else {
            if (K >= nico_chunk_size_of_N()) {
                  return nico_chunked_matrix_of_stan_result(nico_multiply_as_Stan_Math(A, B));
            }
            const int rows_capacity = nico_capacity_for(R);
            const double* A_data = nullptr;
            node* nA = nico_left_operand_of_product(A, R, K, rows_capacity, A_data);
            node* nB = nico_as_matrix_node(B, K, J, nico_capacity_for(K));
            return nico_make_chunked_matrix(nico_arena_new<matrix_times_matrix_node>(nA, A_data, R, K, nB, J,
                                                                                     A_has_var, B_has_var,
                                                                                     rows_capacity),
                                            J);
      }

}

template <typename A, typename B>
inline auto nico_rows_dot_product(const A& a, const B& b) {

      stan::math::check_size_match("rows_dot_product", "Rows of v1", a.rows(), "Rows of v2", b.rows());
      stan::math::check_size_match("rows_dot_product", "Columns of v1", a.cols(), "Columns of v2", b.cols());
      if constexpr (nico_is_column_vector<A>() && nico_is_column_vector<B>()) {
            return nico_elt_multiply(a, b);
      } else {
            const int R = static_cast<int>(a.rows());
            const int K = static_cast<int>(a.cols());
            const int rows_capacity = nico_capacity_for(R);
            node* na = nico_as_matrix_node(a, R, K, rows_capacity);
            node* nb = nico_as_matrix_node(b, R, K, rows_capacity);
            return nico_make_chunked(nico_arena_new<rows_dot_product_node>(na, nb, K, rows_capacity));
      }

}

template <typename A, typename B>
inline Eigen::Matrix<var, 1, -1> nico_columns_dot_product(const A& a, const B& b) {

      stan::math::check_size_match("columns_dot_product", "Rows of v1", a.rows(), "Rows of v2", b.rows());
      stan::math::check_size_match("columns_dot_product", "Columns of v1", a.cols(), "Columns of v2", b.cols());
      const int R = static_cast<int>(a.rows());
      const int K = static_cast<int>(a.cols());
      const int rows_capacity = nico_capacity_for(R);
      node* na = nico_as_matrix_node(a, R, K, rows_capacity);
      node* nb = nico_as_matrix_node(b, R, K, rows_capacity);
      return nico_column_sums(nico_arena_new<matrix_binary_node<op_multiply>>(na, nb, K, rows_capacity), K);

}

template <typename V, typename M>
inline chunked_matrix nico_diag_pre_multiply(const V& v, const M& m) {

      stan::math::check_size_match("diag_pre_multiply", "m1.size()", v.size(), "m2.rows()", m.rows());
      const int R = static_cast<int>(m.rows());
      const int K = static_cast<int>(m.cols());
      const int rows_capacity = nico_capacity_for(R);
      node* nv = nico_as_matrix_node(v, R, 1, rows_capacity);
      node* nm = nico_as_matrix_node(m, R, K, rows_capacity);
      return nico_make_chunked_matrix(nico_arena_new<diag_pre_multiply_node>(nv, nm, K, rows_capacity), K);

}

template <typename M, typename V>
inline chunked_matrix nico_diag_post_multiply(const M& m, const V& v) {

      stan::math::check_size_match("diag_post_multiply", "m2.size()", v.size(), "m1.cols()", m.cols());
      const int R = static_cast<int>(m.rows());
      const int K = static_cast<int>(m.cols());
      if (K >= nico_chunk_size_of_N()) {
            return nico_chunked_matrix_of_stan_result(nico_diag_post_multiply_as_Stan_Math(m, v));
      }
      const int rows_capacity = nico_capacity_for(R);
      node* nm = nico_as_matrix_node(m, R, K, rows_capacity);
      node* nv = nico_as_matrix_node(v, K, 1, nico_capacity_for(K));
      return nico_make_chunked_matrix(nico_arena_new<diag_post_multiply_node>(nm, nv, K, rows_capacity), K);

}

////
//// ---- The hooks' bodies --------------------------------------------------------------------------------------
////
template <typename A, typename B>
template <typename X, typename Y>
auto hook_of_matrix_forms<tag_add, A, B>::apply(const X& a, const Y& b) {

      return nico_matrix_binary<op_add>("add", a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook_of_matrix_forms<tag_subtract, A, B>::apply(const X& a, const Y& b) {

      return nico_matrix_binary<op_subtract>("subtract", a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook_of_matrix_forms<tag_elt_multiply, A, B>::apply(const X& a, const Y& b) {

      return nico_matrix_binary<op_multiply>("elt_multiply", a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook_of_matrix_forms<tag_elt_divide, A, B>::apply(const X& a, const Y& b) {

      return nico_matrix_binary<op_divide>("elt_divide", a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook_of_matrix_forms<tag_divide, A, B>::apply(const X& a, const Y& b) {

      return nico_matrix_binary<op_divide>("divide", a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook_of_matrix_forms<tag_multiply, A, B>::apply(const X& a, const Y& b) {

      if constexpr (hook_of_matrix_forms<tag_multiply, A, B>::scalar_and_matrix) {
            return nico_matrix_binary<op_multiply>("multiply", a, b);
      } else {
            return nico_matrix_product(a, b);
      }

}
template <typename A>
template <typename X>
auto hook_of_matrix_forms<tag_minus, A>::apply(const X& a) {

      return nico_matrix_unary<op_minus>(a);

}
template <typename A>
template <typename X>
auto hook_of_matrix_forms<tag_sum, A>::apply(const X& a) {

      return nico_sum_of_matrix(a);

}
template <typename F, typename T>
template <typename X>
auto unary_hook_of_matrix_forms<F, T, std::enable_if_t<!std::is_void<typename op_of<F>::type>::value
                                                       && is_var_full_matrix_v<T>>>::apply(const X& a) {

      return nico_matrix_unary<typename op_of<F>::type>(a);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_rows_dot_product, A, B>::apply(const X& a, const Y& b) {

      return nico_rows_dot_product(a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_columns_dot_product, A, B>::apply(const X& a, const Y& b) {

      return nico_columns_dot_product(a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_diag_pre_multiply, A, B>::apply(const X& a, const Y& b) {

      return nico_diag_pre_multiply(a, b);

}
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_diag_post_multiply, A, B>::apply(const X& a, const Y& b) {

      return nico_diag_post_multiply(a, b);

}

}  // namespace chunked_var
}  // namespace nico
