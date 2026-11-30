#pragma once
////
//// ---- Nodes of the reductions --------------------------------------------------------------------------------
////
//// dot_product, dot_self, squared_distance and mean: the chain is extended by the row's own
//// function (a .* b, square(x), square(a - b)) and closed by sum, chunk by chunk (nico_sum, chunked_var.hpp).
//// log_sum_exp, variance and sd: two passes over the chunks (the maximum, or the mean, first), the second one
//// forward and backward on the same chunk, with Stan Math's own branches (rev/fun/log_sum_exp.hpp,
//// prim/fun/log_sum_exp.hpp, rev/fun/variance.hpp, rev/fun/sd.hpp).
////
#include <algorithm>
#include <cmath>
#include <vector>

namespace nico {
namespace chunked_var {

////
//// ---- The scalar node of a reduction: the leaves' partials of the pass, times scale --------------------------
////
inline var nico_scalar_node_of_leaves(double value,
                                      const std::vector<leaf*>& leaves,
                                      double scale) {

      int n_with_partials = 0;
      for (leaf* l : leaves) if (l->n_partials_ > 0) ++n_with_partials;
      scalar_node* out = new scalar_node(value, n_with_partials);
      int j = 0;
      for (leaf* l : leaves) {
            if (l->n_partials_ == 0) continue;
            out->leaves_[j] = l;
            if (l->lazy_) {
                  for (int c = 0; c < l->partial_pieces_.n_pieces; ++c) {
                        const int pb = l->partial_pieces_.begin[c];
                        const int pn = l->partial_pieces_.size[c];
                        vector_d_map(l->partials_ + pb, pn) = scale * vector_d_map(l->partials_ + pb, pn);
                  }
                  out->leaf_partials_[j] = l->partials_;
                  l->hand_over_partials();
            } else {
                  out->leaf_partials_[j] = nico_arena_array<double>(l->n_partials_);
                  for (int c = 0; c < l->partial_pieces_.n_pieces; ++c) {
                        const int pb = l->partial_pieces_.begin[c];
                        const int pn = l->partial_pieces_.size[c];
                        vector_d_map(out->leaf_partials_[j] + pb, pn) =
                              scale * vector_d_map(l->partials_ + pb, pn);
                  }
            }
            ++j;
      }
      return var(out);

}

inline std::vector<leaf*> nico_zeroed_leaves_of(node* root) {

      std::vector<leaf*> leaves;
      root->collect_leaves(leaves);
      for (leaf* l : leaves) l->zero_partials();
      return leaves;

}

//// the sum of the rows' values, chunk by chunk (forward only; the caller has bound the workspace)
inline double nico_sum_of_values(chunked_state* s) {

      double total = 0.0;
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int n = s->pieces.size[c];
            s->root->forward(s->pieces.begin[c], n);
            total += vector_d_map(s->root->val_, n).sum();
      }
      return total;

}

////
//// ---- Row-wise function and sum: dot_product, dot_self, squared_distance, mean -------------------------------
////
template <typename A, typename B>
inline var_of_reductions nico_dot_product(const A& a, const B& b) {

      stan::math::check_size_match("dot_product", "Rows of v1", a.size(), "Rows of v2", b.size());
      if (a.size() == 0) return var(0.0);
      return nico_sum(nico_binary<op_multiply>("dot_product", a, b));

}

template <typename A>
inline var nico_dot_self(const A& a) {

      if (a.size() == 0) return var(0.0);
      return nico_sum(nico_unary<op_square>(a));

}

template <typename A, typename B>
inline var nico_squared_distance(const A& a, const B& b) {

      stan::math::check_size_match("squared_distance", "Rows of v1", a.size(), "Rows of v2", b.size());
      if (a.size() == 0) return var(0.0);
      return nico_sum(nico_unary<op_square>(nico_binary<op_subtract>("squared_distance", a, b)));

}

template <typename A>
inline var nico_mean(const A& a) {

      stan::math::check_nonzero_size("mean", "m", a);
      return nico_sum(a) / static_cast<double>(a.size());

}

////
//// ---- log_sum_exp: the maximum first, then sum of exp(x - max) and its derivative, chunk by chunk ------------
////
//// value max + log(sum of exp(x - max)); a maximum that is not finite is the value (prim/fun/log_sum_exp.hpp);
//// derivative exp(x - value) = exp(x - max) / (sum of exp(x - max)) (rev/fun/log_sum_exp.hpp)
template <typename A>
inline var nico_log_sum_exp(const A& a) {

      chunked_state* s = a.functor().s_;
      node* root = s->root;
      if (s->R == 0) return var(stan::math::NEGATIVE_INFTY);
      const nico_workspace_scope workspace(root);
      double max = stan::math::NEGATIVE_INFTY;
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int n = s->pieces.size[c];
            root->forward(s->pieces.begin[c], n);
            max = std::max(max, vector_d_map(root->val_, n).maxCoeff());
      }
      const std::vector<leaf*> leaves = nico_zeroed_leaves_of(root);
      const bool max_is_finite = std::isfinite(max);
      double total = 0.0;
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            root->forward(b, n);
            //// (std::exp one row at a time, as Stan's reverse pass: Eigen's packet exp of -inf is not 0)
            for (int k = 0; k < n; ++k) root->grad_[k] = std::exp(root->val_[k] - max);
            total += vector_d_map(root->grad_, n).sum();
            root->backward(b, n);
      }
      if (!max_is_finite) return nico_scalar_node_of_leaves(max, leaves, 1.0);
      return nico_scalar_node_of_leaves(max + std::log(total), leaves, 1.0 / total);

}

////
//// ---- variance and sd: the mean first, then the squares of x - mean and their derivative, chunk by chunk -----
////
//// variance: value sum of (x - mean)^2 / (R - 1), derivative 2 (x - mean) / (R - 1) (rev/fun/variance.hpp)
template <typename A>
inline var nico_variance(const A& a) {

      stan::math::check_nonzero_size("variance", "m", a);
      chunked_state* s = a.functor().s_;
      node* root = s->root;
      if (s->R == 1) return var{0.0};
      const nico_workspace_scope workspace(root);
      const double size_m1 = s->R - 1;
      const double mean = nico_sum_of_values(s) / s->R;
      const std::vector<leaf*> leaves = nico_zeroed_leaves_of(root);
      double sum_of_squares = 0.0;
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            root->forward(b, n);
            vector_d_map diff(root->grad_, n);
            diff = (vector_d_map(root->val_, n).array() - mean).matrix();
            sum_of_squares += diff.squaredNorm();
            diff *= 2.0 / size_m1;
            root->backward(b, n);
      }
      return nico_scalar_node_of_leaves(sum_of_squares / size_m1, leaves, 1.0);

}

//// sd: value sqrt(sum of (x - mean)^2 / (R - 1)), derivative (x - mean) / (sd (R - 1)), or 1 / sqrt(R) for
//// every row when the sum of squares is below 1e-20 (rev/fun/sd.hpp)
template <typename A>
inline var nico_sd(const A& a) {

      stan::math::check_nonzero_size("sd", "x", a);
      chunked_state* s = a.functor().s_;
      node* root = s->root;
      if (s->R == 1) return var(0.0);
      const nico_workspace_scope workspace(root);
      const double size_m1 = s->R - 1;
      const double mean = nico_sum_of_values(s) / s->R;
      const std::vector<leaf*> leaves = nico_zeroed_leaves_of(root);
      double sum_of_squares = 0.0;
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            root->forward(b, n);
            vector_d_map diff(root->grad_, n);
            diff = (vector_d_map(root->val_, n).array() - mean).matrix();
            sum_of_squares += diff.squaredNorm();
            root->backward(b, n);
      }
      const double sd = std::sqrt(sum_of_squares / size_m1);
      if (sum_of_squares >= 1e-20) return nico_scalar_node_of_leaves(sd, leaves, 1.0 / (sd * size_m1));
      for (leaf* l : leaves) l->zero_partials();
      for (int c = 0; c < s->pieces.n_pieces; ++c) {
            const int b = s->pieces.begin[c];
            const int n = s->pieces.size[c];
            root->forward(b, n);
            vector_d_map(root->grad_, n).setConstant(stan::math::inv_sqrt(static_cast<double>(s->R)));
            root->backward(b, n);
      }
      return nico_scalar_node_of_leaves(sd, leaves, 1.0);

}

////
//// ---- The hooks' bodies --------------------------------------------------------------------------------------
////
template <typename A>
template <typename X>
var hook<tag_dot_self, A>::apply(const X& a) { return nico_dot_self(a); }

template <typename A, typename B>
template <typename X, typename Y>
var hook<tag_dot_product, A, B>::apply(const X& a, const Y& b) { return nico_dot_product(a, b); }

template <typename A, typename B>
template <typename X, typename Y>
var hook<tag_squared_distance, A, B>::apply(const X& a, const Y& b) {

      if constexpr (reduction_of_two_takes_over_v<X, Y>) {
            return nico_squared_distance(a, b);
      } else {
            return stan::math::squared_distance(a, b);
      }

}

template <typename A>
template <typename X>
var hook<tag_log_sum_exp, A>::apply(const X& a) { return nico_log_sum_exp(a); }

template <typename A, typename B>
template <typename X, typename Y>
var hook<tag_log_sum_exp, A, B>::apply(const X& a, const Y& b) { return stan::math::log_sum_exp(a, b); }

template <typename A>
template <typename X>
var hook<tag_mean, A>::apply(const X& a) { return nico_mean(a); }

template <typename A>
template <typename X>
var hook<tag_variance, A>::apply(const X& a) {

      if constexpr (is_chunked_v<X>) {
            return nico_variance(a);
      } else {
            return stan::math::variance(a);
      }

}

template <typename A>
template <typename X>
var hook<tag_sd, A>::apply(const X& a) { return nico_sd(a); }

}  // namespace chunked_var
}  // namespace nico
