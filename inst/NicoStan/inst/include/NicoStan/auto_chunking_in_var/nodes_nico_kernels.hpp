#pragma once
////
//// ---- Nodes of the nico kernels ------------------------------------------------------------------------------
////
//// Each nico_ function's value and derivative are its whole-chunk kernels K
//// (NicoSIMD/auto_chunking_kernels.hpp):
////   - two-argument row-wise functions: binary_kernel_node<K>, part of the chain like any row-wise node;
////   - the row-wise log_sum_exp of a var matrix of R rows: rows_kernel_leaf<K>, read chunk by chunk;
////   - row sums (densities, GLMs, sum_log, dot_product_exp): one scalar node, his chunk loop: per chunk, the
////     forward values of every operand, the chunk's terms and their derivatives, then straight away the backward
////     of every operand on the same chunk; partials of R-row leaves in their own rows, of small leaves summed;
////   - log_sum_exp of R rows: two passes (the largest value, then the sum of exp with its derivative).
////
#include <cmath>
#include <limits>
#include <vector>

namespace nico {
namespace chunked_var {

////
//// ---- Operands as nodes: also arrays (array[] int, array[] real, array of var) -------------------------------
////
template <typename T>
inline int nico_kernel_rows_of(const T& x) {

      if constexpr (nico_is_std_vector_v<T>) {
            return static_cast<int>(x.size());
      } else {
            return nico_rows_of(x);
      }

}

template <typename T>
inline node* nico_kernel_as_node(const T& x, int R, int capacity) {

      using D = std::decay_t<T>;
      if constexpr (nico_is_std_vector_v<D>) {
            using S = nico_std_vector_scalar_t<D>;
            const int n = static_cast<int>(x.size());
            if constexpr (is_var_scalar_v<S>) {
                  Eigen::Matrix<var, -1, 1> x_plain(n);
                  for (int i = 0; i < n; ++i) x_plain.coeffRef(i) = x[i];
                  return nico_arena_new<var_vector_leaf>(x_plain, capacity);
            } else {
                  Eigen::Matrix<double, -1, 1> x_plain(n);
                  for (int i = 0; i < n; ++i) x_plain.coeffRef(i) = static_cast<double>(x[i]);
                  return nico_arena_new<data_vector_leaf>(x_plain, capacity);
            }
      } else if constexpr (std::is_integral<D>::value) {
            return nico_arena_new<data_scalar_leaf>(static_cast<double>(x), R, capacity);
      } else {
            return nico_as_node(x, R, capacity);
      }

}

//// the R of a call: the length of its vectors, which must agree (scalars broadcast)
template <typename... T>
inline int nico_kernel_rows_of_call(const char* function_name, const T&... x) {

      int R = -1;
      const int rows[] = {nico_kernel_rows_of(x)...};
      for (int r : rows) {
            if (r < 0) continue;
            if (R >= 0 && r != R) {
                  stan::math::check_size_match(function_name, "Rows of an argument", r, "Rows of another", R);
            }
            R = r;
      }
      return R;

}

inline bool nico_kernel_has_var(node* n) {

      std::vector<leaf*> leaves;
      n->collect_leaves(leaves);
      for (leaf* l : leaves) if (l->n_partials_ > 0) return true;
      return false;

}

//// the scalar node of a closed chain: value, and each leaf's partials (as nico_sum)
inline var nico_kernel_scalar_node_of(double total, const std::vector<leaf*>& leaves) {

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
//// ---- A var matrix of R rows times a vector (var or data) of its columns: a leaf -----------------------------
////
struct var_matrix_times_vector_leaf : public leaf {

      int K_;
      double* X_values_;
      double* v_values_;
      bool v_is_var_;
      leaf* vector_leaf_;

      template <typename TV>
      var_matrix_times_vector_leaf(const Eigen::Matrix<var, -1, -1>& X, const TV& v, int capacity)
          : leaf(static_cast<int>(X.rows()), capacity,
                 static_cast<int>(X.size()), true),
            K_(static_cast<int>(X.cols())), X_values_(nico_arena_array<double>(static_cast<int>(X.size()))),
            v_values_(nico_arena_array<double>(static_cast<int>(v.size()))), v_is_var_(is_var_vector_v<TV>),
            vector_leaf_(nullptr) {

            Eigen::Map<Eigen::Matrix<vari*, -1, -1>>(varis_, R_, K_) = X.vi();
            Eigen::Map<Eigen::Matrix<double, -1, -1>>(X_values_, R_, K_) = X.val();
            if constexpr (is_var_vector_v<TV>) {
                  const Eigen::Matrix<var, -1, 1> v_plain = v;
                  vector_leaf_ = nico_arena_new<var_vector_leaf>(v_plain, K_);
                  vector_leaf_->lazy_ = false;
                  vector_leaf_->ensure_partials();
                  vector_d_map(v_values_, K_) = v_plain.val();
            } else {
                  vector_d_map(v_values_, K_) = v;
            }

      }
      void forward(int b, int n) override {

            Eigen::Map<Eigen::Matrix<double, -1, -1>> X(X_values_, R_, K_);
            vector_d_map(val_, n).noalias() = X.middleRows(b, n) * vector_d_map(v_values_, K_);

      }
      void backward(int b, int n) override {

            Eigen::Map<Eigen::Matrix<double, -1, -1>> X(X_values_, R_, K_);
            if (partials_ == nullptr) {
                  //// (lazy: the chunk's gradient straight into the varis of X's rows)
                  const vector_d_map g(grad_, n);
                  for (int j = 0; j < K_; ++j) {
                        vari** column = varis_ + static_cast<std::ptrdiff_t>(j) * R_ + b;
                        for (int k = 0; k < n; ++k) column[k]->adj_ += g[k] * v_values_[j];
                  }
            } else {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> X_partials(partials_, R_, K_);
                  X_partials.middleRows(b, n).noalias() += vector_d_map(grad_, n)
                                                            * vector_d_map(v_values_, K_).transpose();
            }
            if (v_is_var_) {
                  vector_d_map(vector_leaf_->partials_, K_).noalias() += X.middleRows(b, n).transpose()
                                                                           * vector_d_map(grad_, n);
            }

      }
      void collect_leaves(std::vector<leaf*>& leaves) override {

            leaf::collect_leaves(leaves);
            if (vector_leaf_ != nullptr) vector_leaf_->collect_leaves(leaves);

      }

};

//// the linear predictor alpha + x beta of a GLM, as a node of R rows (x data or var, alpha a scalar or a vector)
template <typename TX, typename TA, typename TB>
inline node* nico_kernel_linear_predictor(const TX& x, const TA& alpha, const TB& beta, int R, int capacity) {

      stan::math::check_size_match("glm", "Columns of x", x.cols(), "Rows of beta", beta.size());
      node* x_beta = nullptr;
      if constexpr (nico_is_var_matrix_v<TX>) {
            const Eigen::Matrix<var, -1, -1> x_plain = x;
            x_beta = nico_arena_new<var_matrix_times_vector_leaf>(x_plain, beta, capacity);
      } else if constexpr (is_var_vector_v<TB>) {
            const Eigen::Matrix<double, -1, -1> x_plain = x;
            const Eigen::Matrix<var, -1, 1> beta_plain = beta;
            x_beta = nico_arena_new<data_matrix_times_var_vector_leaf>(x_plain, beta_plain, capacity);
      } else {
            const Eigen::Matrix<double, -1, 1> x_times_beta = Eigen::Matrix<double, -1, -1>(x) * Eigen::Matrix<double, -1, 1>(beta);
            x_beta = nico_arena_new<data_vector_leaf>(x_times_beta, capacity);
      }
      if constexpr (std::is_arithmetic<std::decay_t<TA>>::value) {
            if (static_cast<double>(alpha) == 0.0) return x_beta;
      }
      return nico_arena_new<binary_node<op_add>>(x_beta, nico_kernel_as_node(alpha, R, capacity));

}

////
//// ---- Two-argument row-wise functions: K::value(a, b, y, n), K::derivative(a, b, y, dy, da, db, n) -----------
////
template <typename K>
struct binary_kernel_node : public node {

      node* a_;
      node* b_;
      double* da_;
      double* db_;

      binary_kernel_node(node* a, node* b)
          : node(a->R_, a->capacity_), a_(a), b_(b), da_(nullptr), db_(nullptr) {}
      //// its workspace: val_, grad_, da_ and db_ of one chunk
      std::size_t n_workspace() const override { return 4 * rows_of_workspace(); }
      void bind_workspace(double* w) override {

            node::bind_workspace(w);
            da_ = w + 2 * rows_of_workspace();
            db_ = w + 3 * rows_of_workspace();

      }
      void forward(int b, int n) override {

            a_->forward(b, n);
            if (b_ != a_) b_->forward(b, n);
            K::value(a_->val_, b_->val_, val_, n);

      }
      void backward(int b, int n) override {

            K::derivative(a_->val_, b_->val_, val_, grad_, da_, db_, n);
            if (a_ == b_) {
                  vector_d_map(a_->grad_, n) = vector_d_map(da_, n) + vector_d_map(db_, n);
                  a_->backward(b, n);
            } else {
                  vector_d_map(a_->grad_, n) = vector_d_map(da_, n);
                  a_->backward(b, n);
                  vector_d_map(b_->grad_, n) = vector_d_map(db_, n);
                  b_->backward(b, n);
            }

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

template <typename K, typename A, typename B>
inline chunked_vector nico_kernel_binary(const char* function_name, const A& a, const B& b) {

      const int R = nico_kernel_rows_of_call(function_name, a, b);
      const int capacity = nico_capacity_for(R);
      node* na = nico_kernel_as_node(a, R, capacity);
      node* nb = nico_kernel_as_node(b, R, capacity);
      return nico_make_chunked(nico_arena_new<binary_kernel_node<K>>(na, nb));

}

////
//// ---- A row-wise reduction of a var matrix of R rows: K::value(x, R, C, b, n, y), K::derivative(...) ---------
////
template <typename K>
struct rows_kernel_leaf : public leaf {

      int C_;
      double* x_values_;

      rows_kernel_leaf(const Eigen::Matrix<var, -1, -1>& x, int capacity)
          : leaf(static_cast<int>(x.rows()), capacity, static_cast<int>(x.size()), false),
            C_(static_cast<int>(x.cols())),
            x_values_(nico_arena_array<double>(static_cast<int>(x.size()))) {

            Eigen::Map<Eigen::Matrix<vari*, -1, -1>>(varis_, R_, C_) = x.vi();
            Eigen::Map<Eigen::Matrix<double, -1, -1>>(x_values_, R_, C_) = x.val();

      }
      void forward(int b, int n) override {

            K::value(x_values_, R_, C_, b, n, val_);

      }
      void backward(int b, int n) override {

            K::derivative(x_values_, R_, C_, b, n, val_, grad_, partials_);

      }

};

template <typename K, typename A>
inline chunked_vector nico_kernel_rows(const A& a) {

      const Eigen::Matrix<var, -1, -1> x = a;
      const int R = static_cast<int>(x.rows());
      return nico_make_chunked(nico_arena_new<rows_kernel_leaf<K>>(x, nico_capacity_for(R)));

}

////
//// ---- A row sum closed into one scalar node: K::chunk(in, d, n, settings, work) returns the chunk's sum ------
////
//// in[j] = the chunk's values of operand j; d[j] = where the chunk's d term / d operand j goes (nullptr when the
//// operand has no var); work = K::n_work blocks of one chunk each.
template <typename K, int M>
inline var nico_kernel_row_sum(node* const (&operands)[M], int R, double constant,
                               const typename K::settings& settings) {

      const pieces_t pieces = nico_pieces_of(R);
      const int capacity = pieces.max_size;
      std::vector<leaf*> leaves;
      for (int j = 0; j < M; ++j) operands[j]->collect_leaves(leaves);
      for (leaf* l : leaves) l->zero_partials();
      const nico_workspace_scope workspace(operands, M);
      //// the distinct operand nodes, and which of them have var leaves
      node* distinct[M];
      bool distinct_has_var[M];
      int slot_of[M];
      int n_distinct = 0;
      for (int j = 0; j < M; ++j) {
            int s = -1;
            for (int k = 0; k < n_distinct; ++k) if (distinct[k] == operands[j]) s = k;
            if (s < 0) {
                  s = n_distinct++;
                  distinct[s] = operands[j];
                  distinct_has_var[s] = nico_kernel_has_var(operands[j]);
            }
            slot_of[j] = s;
      }
      double* d_buffers[M];
      for (int j = 0; j < M; ++j) {
            d_buffers[j] = distinct_has_var[slot_of[j]] ? nico_arena_array<double>(capacity) : nullptr;
      }
      double* work = nico_arena_array<double>(capacity * (K::n_work > 0 ? K::n_work : 1));
      double total = 0.0;
      for (int c = 0; c < pieces.n_pieces; ++c) {
            const int b = pieces.begin[c];
            const int n = pieces.size[c];
            for (int s = 0; s < n_distinct; ++s) distinct[s]->forward(b, n);
            const double* in[M];
            for (int j = 0; j < M; ++j) in[j] = operands[j]->val_;
            total += K::chunk(in, d_buffers, n, settings, work);
            for (int s = 0; s < n_distinct; ++s) {
                  if (!distinct_has_var[s]) continue;
                  vector_d_map g(distinct[s]->grad_, n);
                  g.setZero();
                  for (int j = 0; j < M; ++j) if (slot_of[j] == s) g += vector_d_map(d_buffers[j], n);
                  distinct[s]->backward(b, n);
            }
      }
      return nico_kernel_scalar_node_of(total + constant, leaves);

}

////
//// ---- log_sum_exp of R rows ------------------------------------------------------------------------------
//// (K::largest(x, n), K::sum_and_weights(x, largest, n, w); the partials scaled by 1 / S at the end)
////
template <typename K>
inline var nico_kernel_log_sum_exp_of_rows(node* x) {

      const int R = x->R_;
      if (R == 0) return var(-std::numeric_limits<double>::infinity());
      const pieces_t pieces = nico_pieces_of(R);
      std::vector<leaf*> leaves;
      x->collect_leaves(leaves);
      for (leaf* l : leaves) l->zero_partials();
      const nico_workspace_scope workspace(x);
      double largest = -std::numeric_limits<double>::infinity();
      for (int c = 0; c < pieces.n_pieces; ++c) {
            x->forward(pieces.begin[c], pieces.size[c]);
            largest = std::fmax(largest, K::largest(x->val_, pieces.size[c]));
      }
      if (!std::isfinite(largest)) return nico_kernel_scalar_node_of(largest, leaves);
      double S = 0.0;
      for (int c = 0; c < pieces.n_pieces; ++c) {
            const int b = pieces.begin[c];
            const int n = pieces.size[c];
            x->forward(b, n);
            S += K::sum_and_weights(x->val_, largest, n, x->grad_);
            x->backward(b, n);
      }
      const double inverse_of_S = 1.0 / S;
      for (leaf* l : leaves) {
            for (int c = 0; c < l->partial_pieces_.n_pieces; ++c) {
                  vector_d_map(l->partials_ + l->partial_pieces_.begin[c], l->partial_pieces_.size[c])
                      *= inverse_of_S;
            }
      }
      return nico_kernel_scalar_node_of(largest + K::log_of_sum(S), leaves);

}

////
//// ---- The ordered logistic GLM: K::chunk(eta, y, cuts, K_cuts, n, d_eta, d_cuts) returns the chunk's sum -----
////
template <typename K>
inline var nico_kernel_ordered_logistic_row_sum(node* eta, const int* y, int R, const double* cuts_values,
                                                int n_cuts, leaf* cuts_leaf) {

      const pieces_t pieces = nico_pieces_of(R);
      std::vector<leaf*> leaves;
      eta->collect_leaves(leaves);
      if (cuts_leaf != nullptr) cuts_leaf->collect_leaves(leaves);
      for (leaf* l : leaves) l->zero_partials();
      const nico_workspace_scope workspace(eta);
      const bool eta_has_var = nico_kernel_has_var(eta);
      double* d_cuts = cuts_leaf != nullptr ? cuts_leaf->partials_ : nullptr;
      double total = 0.0;
      for (int c = 0; c < pieces.n_pieces; ++c) {
            const int b = pieces.begin[c];
            const int n = pieces.size[c];
            eta->forward(b, n);
            total += K::chunk(eta->val_, y + b, cuts_values, n_cuts, n, eta_has_var ? eta->grad_ : nullptr,
                              d_cuts);
            if (eta_has_var) eta->backward(b, n);
      }
      return nico_kernel_scalar_node_of(total, leaves);

}

////
//// ---- The kernel of a hook's body, named through the call's own argument type --------------------------------
//// (so that it is looked up when the call is made, after NicoSIMD has defined it)
////
template <typename K, typename T>
struct nico_kernel_of {
      using type = K;
};

////
//// ---- The hooks' bodies --------------------------------------------------------------------------------------
////
template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_nico_log_sum_exp_pair, A, B>::apply(const X& a, const Y& b) {

      return nico_kernel_binary<kernel_nico_log_sum_exp_pair>("nico_log_sum_exp", a, b);

}

template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_nico_log_diff_exp, A, B>::apply(const X& a, const Y& b) {

      return nico_kernel_binary<kernel_nico_log_diff_exp>("nico_log_diff_exp", a, b);

}

template <typename A, typename B>
template <typename X, typename Y>
auto hook<tag_nico_inv_Phi_from_log_p, A, B>::apply(const X& a, const Y& b) {

      return nico_kernel_binary<kernel_nico_inv_Phi_from_log_p>("nico_inv_Phi_from_log_p", a, b);

}

template <typename A>
template <typename X>
auto hook<tag_nico_log_sum_exp_2d, A>::apply(const X& a) {

      return nico_kernel_rows<kernel_nico_log_sum_exp_2d>(a);

}

template <typename P, typename Y, typename Mu, typename Sigma>
template <typename X1, typename X2, typename X3>
auto hook<tag_nico_normal_lpdf, P, Y, Mu, Sigma>::apply(const X1& y, const X2& mu, const X3& sigma) {

      using K = typename nico_kernel_of<kernel_nico_normal_lpdf, X1>::type;
      constexpr bool propto = P::value;
      const int R = nico_kernel_rows_of_call("nico_normal_lpdf", y, mu, sigma);
      const int capacity = nico_capacity_for(R);
      node* const operands[3] = {nico_kernel_as_node(y, R, capacity), nico_kernel_as_node(mu, R, capacity),
                                 nico_kernel_as_node(sigma, R, capacity)};
      typename K::settings settings;
      settings.include_log_sigma = !propto || nico_is_var_operand_v<Sigma>;
      const double constant = propto ? 0.0 : R * stan::math::NEG_LOG_SQRT_TWO_PI;
      return nico_kernel_row_sum<K, 3>(operands, R, constant, settings);

}

template <typename P, typename Y, typename A, typename B>
template <typename X1, typename X2, typename X3>
auto hook<tag_nico_beta_lpdf, P, Y, A, B>::apply(const X1& y, const X2& a, const X3& b) {

      using K = typename nico_kernel_of<kernel_nico_beta_lpdf, X1>::type;
      constexpr bool propto = P::value;
      const int R = nico_kernel_rows_of_call("beta_lpdf", y, a, b);
      const int capacity = nico_capacity_for(R);
      node* const operands[3] = {nico_kernel_as_node(y, R, capacity), nico_kernel_as_node(a, R, capacity),
                                 nico_kernel_as_node(b, R, capacity)};
      constexpr bool y_var = nico_is_var_operand_v<Y>;
      constexpr bool a_var = nico_is_var_operand_v<A>;
      constexpr bool b_var = nico_is_var_operand_v<B>;
      typename K::settings settings;
      settings.include_lgamma_a = !propto || a_var;
      settings.include_lgamma_b = !propto || b_var;
      settings.include_log_y = !propto || y_var || a_var;
      settings.include_log1m_y = !propto || y_var || b_var;
      settings.include_lgamma_a_plus_b = !propto || a_var || b_var;
      return nico_kernel_row_sum<K, 3>(operands, R, 0.0, settings);

}

template <typename P, typename Y, typename X, typename Alpha, typename Beta, typename Nu, typename Sigma>
template <typename X1, typename X2, typename X3, typename X4, typename X5, typename X6>
auto hook<tag_nico_student_t_id_glm_lpdf, P, Y, X, Alpha, Beta, Nu, Sigma>::apply(const X1& y, const X2& x,
                                                                               const X3& alpha, const X4& beta,
                                                                               const X5& nu, const X6& sigma) {

      using K = typename nico_kernel_of<kernel_nico_student_t_id_glm_lpdf, X1>::type;
      constexpr bool propto = P::value;
      const int R = static_cast<int>(x.rows());
      const char* function_name = "nico_student_t_id_glm_lpdf";
      stan::math::check_consistent_size(function_name, "Vector of dependent variables", y, R);
      stan::math::check_consistent_size(function_name, "Vector of intercepts", alpha, R);
      stan::math::check_positive_finite(function_name, "Degrees of freedom parameter", stan::math::value_of(nu));
      stan::math::check_positive_finite(function_name, "Scale parameter", stan::math::value_of(sigma));
      if (R == 0) return var(0.0);
      const int capacity = nico_capacity_for(R);
      node* const operands[4] = {nico_kernel_as_node(y, R, capacity),
                                 nico_kernel_linear_predictor(x, alpha, beta, R, capacity),
                                 nico_kernel_as_node(nu, R, capacity), nico_kernel_as_node(sigma, R, capacity)};
      typename K::settings settings;
      settings.include_log_sqrt_pi = !propto;
      settings.include_terms_of_nu = !propto || nico_is_var_operand_v<Nu>;
      settings.include_log_sigma = !propto || nico_is_var_operand_v<Sigma>;
      return nico_kernel_row_sum<K, 4>(operands, R, 0.0, settings);

}

template <typename P, typename Y, typename X, typename Alpha, typename Beta, typename Sigma>
template <typename X1, typename X2, typename X3, typename X4, typename X5>
auto hook<tag_nico_normal_id_glm_lpdf, P, Y, X, Alpha, Beta, Sigma>::apply(const X1& y, const X2& x,
                                                                         const X3& alpha, const X4& beta,
                                                                         const X5& sigma) {

      using K = typename nico_kernel_of<kernel_nico_normal_id_glm_lpdf, X1>::type;
      constexpr bool propto = P::value;
      const int R = static_cast<int>(x.rows());
      const char* function_name = "nico_normal_id_glm_lpdf";
      stan::math::check_consistent_size(function_name, "Vector of dependent variables", y, R);
      stan::math::check_consistent_size(function_name, "Vector of intercepts", alpha, R);
      stan::math::check_positive_finite(function_name, "Scale vector", stan::math::value_of(sigma));
      if (R == 0) return var(0.0);
      const int capacity = nico_capacity_for(R);
      node* const operands[3] = {nico_kernel_as_node(y, R, capacity),
                                 nico_kernel_linear_predictor(x, alpha, beta, R, capacity),
                                 nico_kernel_as_node(sigma, R, capacity)};
      typename K::settings settings;
      settings.include_log_sigma = !propto || nico_is_var_operand_v<Sigma>;
      const double constant = propto ? 0.0 : R * stan::math::NEG_LOG_SQRT_TWO_PI;
      return nico_kernel_row_sum<K, 3>(operands, R, constant, settings);

}

template <typename P, typename Y, typename X, typename Alpha, typename Beta, typename Shape>
template <typename X1, typename X2, typename X3, typename X4, typename X5>
auto hook<tag_nico_weibull_log_glm_lpdf, P, Y, X, Alpha, Beta, Shape>::apply(const X1& y, const X2& x,
                                                                           const X3& alpha, const X4& beta,
                                                                           const X5& shape) {

      using K = typename nico_kernel_of<kernel_nico_weibull_log_glm_lpdf, X1>::type;
      constexpr bool propto = P::value;
      const int R = static_cast<int>(x.rows());
      const char* function_name = "nico_weibull_log_glm_lpdf";
      stan::math::check_consistent_size(function_name, "Random variable", y, R);
      stan::math::check_consistent_size(function_name, "Vector of intercepts", alpha, R);
      stan::math::check_positive_finite(function_name, "Shape parameter", stan::math::value_of(shape));
      if (R == 0) return var(0.0);
      const int capacity = nico_capacity_for(R);
      node* const operands[3] = {nico_kernel_as_node(y, R, capacity),
                                 nico_kernel_linear_predictor(x, alpha, beta, R, capacity),
                                 nico_kernel_as_node(shape, R, capacity)};
      typename K::settings settings;
      settings.include_terms_of_shape = !propto || nico_is_var_operand_v<Shape>;
      const var value = nico_kernel_row_sum<K, 3>(operands, R, 0.0, settings);
      //// a negative y gives negative infinity, as in weibull_lpdf
      if (value.val() == -std::numeric_limits<double>::infinity()) return var(value.val());
      return value;

}

template <typename Y, typename X, typename Alpha, typename Beta, typename Shape>
template <typename X1, typename X2, typename X3, typename X4, typename X5>
auto hook<tag_nico_weibull_log_glm_lccdf, Y, X, Alpha, Beta, Shape>::apply(const X1& y, const X2& x,
                                                                         const X3& alpha, const X4& beta,
                                                                         const X5& shape) {

      using K = typename nico_kernel_of<kernel_nico_weibull_log_glm_lccdf, X1>::type;
      const int R = static_cast<int>(x.rows());
      const char* function_name = "nico_weibull_log_glm_lccdf";
      stan::math::check_consistent_size(function_name, "Random variable", y, R);
      stan::math::check_consistent_size(function_name, "Vector of intercepts", alpha, R);
      stan::math::check_positive_finite(function_name, "Shape parameter", stan::math::value_of(shape));
      if (R == 0) return var(0.0);
      const int capacity = nico_capacity_for(R);
      node* const operands[3] = {nico_kernel_as_node(y, R, capacity),
                                 nico_kernel_linear_predictor(x, alpha, beta, R, capacity),
                                 nico_kernel_as_node(shape, R, capacity)};
      typename K::settings settings;
      return nico_kernel_row_sum<K, 3>(operands, R, 0.0, settings);

}

template <typename P, typename Y, typename X, typename Beta, typename Cuts>
template <typename X1, typename X2, typename X3, typename X4>
auto hook<tag_nico_ordered_logistic_glm_lpmf, P, Y, X, Beta, Cuts>::apply(const X1& y, const X2& x,
                                                                        const X3& beta, const X4& cuts) {

      using K = typename nico_kernel_of<kernel_nico_ordered_logistic_glm_lpmf, X1>::type;
      const char* function_name = "nico_ordered_logistic_glm_lpmf";
      const int R = static_cast<int>(x.rows());
      const int n_cuts = static_cast<int>(cuts.size());
      stan::math::check_consistent_size(function_name, "Vector of dependent variables", y, R);
      stan::math::check_bounded(function_name, "Vector of dependent variables", y, 1, n_cuts + 1);
      const Eigen::Matrix<double, -1, 1> cuts_values = stan::math::value_of(cuts);
      stan::math::check_ordered(function_name, "Cut-points", cuts_values);
      if (n_cuts > 0) {
            stan::math::check_finite(function_name, "Final cut-point", cuts_values.coeff(n_cuts - 1));
            stan::math::check_finite(function_name, "First cut-point", cuts_values.coeff(0));
      }
      if (R == 0) return var(0.0);
      const int capacity = nico_capacity_for(R);
      int* y_arena = nico_arena_array<int>(R);
      for (int i = 0; i < R; ++i) y_arena[i] = y[i];
      double* cuts_arena = nico_arena_array<double>(n_cuts);
      vector_d_map(cuts_arena, n_cuts) = cuts_values;
      leaf* cuts_leaf = nullptr;
      if constexpr (is_var_vector_v<Cuts>) {
            const Eigen::Matrix<var, -1, 1> cuts_plain = cuts;
            cuts_leaf = nico_arena_new<var_vector_leaf>(cuts_plain, 1);
      }
      node* eta = nico_kernel_linear_predictor(x, 0.0, beta, R, capacity);
      return nico_kernel_ordered_logistic_row_sum<K>(eta, y_arena, R, cuts_arena, n_cuts, cuts_leaf);

}

template <typename A>
template <typename X>
auto hook<tag_nico_log_sum_exp, A>::apply(const X& a) {

      const int R = nico_rows_of(a);
      return nico_kernel_log_sum_exp_of_rows<kernel_nico_log_sum_exp>(nico_as_node(a, R, nico_capacity_for(R)));

}

template <typename A>
template <typename X>
auto hook<tag_nico_sum_log, A>::apply(const X& a) {

      using K = typename nico_kernel_of<kernel_nico_sum_log, X>::type;
      const int R = nico_rows_of(a);
      node* const operands[1] = {nico_as_node(a, R, nico_capacity_for(R))};
      typename K::settings settings;
      return nico_kernel_row_sum<K, 1>(operands, R, 0.0, settings);

}

template <typename W, typename A>
template <typename X, typename Y>
auto hook<tag_nico_dot_product_exp, W, A>::apply(const X& w, const Y& a) {

      using K = typename nico_kernel_of<kernel_nico_dot_product_exp, X>::type;
      const int R = nico_kernel_rows_of_call("nico_dot_product_exp", w, a);
      const int capacity = nico_capacity_for(R);
      node* const operands[2] = {nico_kernel_as_node(w, R, capacity), nico_kernel_as_node(a, R, capacity)};
      typename K::settings settings;
      return nico_kernel_row_sum<K, 2>(operands, R, 0.0, settings);

}

}  // namespace chunked_var
}  // namespace nico
