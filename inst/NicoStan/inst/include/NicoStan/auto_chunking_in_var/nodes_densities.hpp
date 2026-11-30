#pragma once
////
//// ---- Nodes of the densities ----
////
//// A vectorised density of R rows closes the chunked chain of each of its arguments into ONE scalar node, chunk
//// by chunk, as BayesMVP's chunk loop: the chunk's values of every argument (forward), Stan's own checks of
//// those values, the density's value and partials (Stan Math's own formulas and branches, prim/prob of the
//// runtime), then straight away the backward of every var argument on the same chunk. propto drops exactly the
//// terms Stan drops (include_summand: a term is kept when propto is false or one of its arguments is var). Where
//// Stan returns LOG_ZERO (a row outside the support), the node returns LOG_ZERO, after every check has run.
////
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <cmath>
#include <vector>

namespace nico {
namespace chunked_var {

using vector_d_cmap = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;

////
//// ---- Leaves of a density's arguments ----------------------------------------------------------------------
////
//// R rows of var (Eigen vector, row vector or matrix, or std::vector), read through their varis
struct nico_density_var_leaf : public leaf {

      nico_density_var_leaf(int R, int capacity, int n_partials) : leaf(R, capacity, n_partials, true) {}
      void forward(int b, int n) override {

            for (int k = 0; k < n; ++k) val_[k] = varis_[b + k]->val_;

      }
      void backward(int b, int n) override {

            if (partials_ != nullptr) {
                  for (int k = 0; k < n; ++k) partials_[b + k] += grad_[k];
            } else {
                  for (int k = 0; k < n; ++k) varis_[b + k]->adj_ += grad_[k];
            }

      }

};

//// R rows of data, read in place (the argument outlives the density's call; nothing reads it afterwards)
template <typename S>
struct nico_density_data_leaf : public leaf {

      const S* x_;

      nico_density_data_leaf(const S* x, int R, int capacity) : leaf(R, capacity, 0, false), x_(x) {}
      void forward(int b, int n) override {

            for (int k = 0; k < n; ++k) val_[k] = static_cast<double>(x_[b + k]);

      }
      void backward(int b, int n) override {}

};

template <typename T>
inline int nico_density_rows(const T& x) {

      constexpr int kind = nico_density_kind<T>();
      if constexpr (kind == density_data_scalar || kind == density_var_scalar) {
            return -1;
      } else {
            return static_cast<int>(x.size());
      }

}

//// the varis of R rows of var (a matrix column by column)
template <typename T>
inline void nico_density_fill_varis(const T& x, vari** varis) {

      using D = std::decay_t<T>;
      if constexpr (nico_density_std_vector<D>::value) {
            for (size_t i = 0; i < x.size(); ++i) varis[i] = x[i].vi_;
      } else {
            const auto& x_ref = stan::math::to_ref(x);
            const Eigen::Index n_rows = x_ref.rows();
            if (x_ref.cols() == 1 || x_ref.rows() == 1) {
                  for (Eigen::Index i = 0; i < x_ref.size(); ++i) varis[i] = x_ref.coeff(i).vi_;
            } else {
                  for (Eigen::Index k = 0; k < x_ref.cols(); ++k) {
                        for (Eigen::Index i = 0; i < n_rows; ++i) varis[k * n_rows + i] = x_ref.coeff(i, k).vi_;
                  }
            }
      }

}

template <typename D>
constexpr bool nico_density_is_contiguous() {

      if constexpr (!static_cast<bool>(Eigen::internal::has_direct_access<D>::ret)) {
            return false;
      } else {
            return Eigen::internal::inner_stride_at_compile_time<D>::ret == 1;
      }

}

template <typename T>
inline node* nico_density_data_node(const T& x, int R, int capacity) {

      using D = std::decay_t<T>;
      if constexpr (nico_density_std_vector<D>::value) {
            return nico_arena_new<nico_density_data_leaf<typename D::value_type>>(x.data(), R, capacity);
      } else if constexpr (nico_density_is_contiguous<D>()) {
            return nico_arena_new<nico_density_data_leaf<typename D::Scalar>>(x.data(), R, capacity);
      } else {
            double* copy = nico_arena_array<double>(R);
            for (int i = 0; i < R; ++i) copy[i] = static_cast<double>(x.coeff(i));
            return nico_arena_new<nico_density_data_leaf<double>>(copy, R, capacity);
      }

}

//// one argument as a node over the chunk: a chunked chain's own root, a leaf otherwise
template <typename T>
inline node* nico_density_node(const T& x, int R, int capacity) {

      using D = std::decay_t<T>;
      constexpr int kind = nico_density_kind<D>();
      if constexpr (is_chunked_v<D>) {
            return x.functor().s_->root;
      } else if constexpr (kind == density_var_scalar) {
            return nico_arena_new<var_scalar_leaf>(x, R, capacity);
      } else if constexpr (kind == density_data_scalar) {
            return nico_arena_new<data_scalar_leaf>(static_cast<double>(x), R, capacity);
      } else if constexpr (kind == density_var_rows) {
            nico_density_var_leaf* l = nico_arena_new<nico_density_var_leaf>(R, capacity, R);
            nico_density_fill_varis(x, l->varis_);
            return l;
      } else {
            return nico_density_data_node(x, R, capacity);
      }

}

template <typename... Ts>
constexpr int nico_density_var_mask() {

      int mask = 0;
      int a = 0;
      ((mask |= (nico_density_is_var_v<Ts> ? (1 << a) : 0), ++a), ...);
      return mask;

}

template <typename... Ts>
constexpr int nico_density_scalar_mask() {

      int mask = 0;
      int a = 0;
      ((mask |= ((nico_density_kind<Ts>() == density_data_scalar || nico_density_kind<Ts>() == density_var_scalar)
                       ? (1 << a)
                       : 0),
        ++a),
       ...);
      return mask;

}

////
//// ---- The scalar node of a density: one vari on Stan's tape, its partials the leaves' own -------------------
////
//// (each leaf's partials array is handed to the node; a lazy leaf is left with none, any other with a new one)
inline var nico_density_scalar_node(double value, const std::vector<leaf*>& leaves) {

      int n_with_partials = 0;
      for (leaf* l : leaves) {
            if (l->n_partials_ > 0) ++n_with_partials;
      }
      scalar_node* out = new scalar_node(value, n_with_partials);
      int j = 0;
      for (leaf* l : leaves) {
            if (l->n_partials_ == 0) continue;
            out->leaves_[j] = l;
            out->leaf_partials_[j] = l->partials_;
            l->hand_over_partials();
            ++j;
      }
      return var(out);

}

////
//// ---- The chunk given to an elementwise density's kernel ---------------------------------------------------
////
//// v: the chunk's values of each argument (a scalar argument: its one value in every row);
//// d: the partials of each var argument, row by row, written by the kernel
struct density_chunk {

      int n;
      const double* v[5];
      double* d[5];

};

//// the values of argument a for a check: one double for a scalar argument, the chunk's rows otherwise
template <int S, int a, typename F>
inline void nico_density_values(const density_chunk& c, F&& f) {

      if constexpr (((S >> a) & 1) != 0) {
            f(c.v[a][0]);
      } else {
            f(vector_d_cmap(c.v[a], c.n));
      }

}

//// a sum over the chunk's rows of f(row); a scalar argument's f is one value times the rows
template <bool is_scalar, typename F>
inline double nico_density_sum_over_rows(int n, F&& f) {

      if constexpr (is_scalar) {
            return n == 0 ? 0.0 : f(0) * n;
      } else {
            double total = 0.0;
            for (int i = 0; i < n; ++i) total += f(i);
            return total;
      }

}

////
//// ---- The chunk loop of an elementwise density (every argument a scalar or R rows) ---------------------------
////
template <typename K, bool propto, typename... Ts>
inline var nico_density_elementwise(const Ts&... x) {

      constexpr int A = sizeof...(Ts);
      constexpr int V = nico_density_var_mask<Ts...>();
      constexpr int S = nico_density_scalar_mask<Ts...>();
      K::check_sizes(x...);
      const int rows[A] = {nico_density_rows(x)...};
      int R = 0;
      for (int a = 0; a < A; ++a) {
            if (rows[a] > R) R = rows[a];
      }
      const pieces_t pieces = nico_pieces_of(R);
      const int capacity = pieces.max_size > 0 ? pieces.max_size : 1;
      node* nodes[A] = {nico_density_node(x, R, capacity)...};
      const nico_workspace_scope workspace(nodes, A);
      density_chunk c;
      ////
      //// ---- No rows: Stan's checks of the scalar arguments, then 0 ----------------------------------------
      ////
      if (R == 0) {

            if constexpr (!K::size_zero_first) {
                  for (int a = 0; a < A; ++a) {
                        if (((S >> a) & 1) != 0) nodes[a]->forward(0, 1);
                        c.v[a] = nodes[a]->val_;
                  }
                  c.n = 0;
                  K::template check<S>(c);
            }
            return var(0.0);

      }
      std::vector<leaf*> leaves;
      for (int a = 0; a < A; ++a) {
            if (((V >> a) & 1) != 0) nodes[a]->collect_leaves(leaves);
      }
      for (leaf* l : leaves) l->zero_partials();
      for (int a = 0; a < A; ++a) c.d[a] = ((V >> a) & 1) != 0 ? nico_arena_array<double>(capacity) : nullptr;
      double total = 0.0;
      bool log_zero = false;
      ////
      //// ---- Chunk by chunk: forward, Stan's checks, value and partials, backward -----------------------------
      ////
      for (int p = 0; p < pieces.n_pieces; ++p) {

            const int b = pieces.begin[p];
            const int n = pieces.size[p];
            for (int a = 0; a < A; ++a) {
                  nodes[a]->forward(b, n);
                  c.v[a] = nodes[a]->val_;
            }
            c.n = n;
            K::template check<S>(c);
            total += K::template lp<propto, V, S>(c, log_zero);
            for (int a = 0; a < A; ++a) {
                  if (((V >> a) & 1) == 0) continue;
                  vector_d_map(nodes[a]->grad_, n) = vector_d_map(c.d[a], n);
                  nodes[a]->backward(b, n);
            }

      }
      if (log_zero) return var(stan::math::LOG_ZERO);
      return nico_density_scalar_node(total, leaves);

}

template <typename Self>
struct nico_density_elementwise_kernel {

      template <bool propto, typename... X>
      static var call(const X&... x) {

            return nico_density_elementwise<Self, propto>(x...);

      }

};

////
//// ---- normal_lpdf(y | mu, sigma): prim/prob/normal_lpdf.hpp 41-105 -----------------------------------------
////
struct kernel_normal_lpdf : nico_density_elementwise_kernel<kernel_normal_lpdf> {

      static constexpr const char* function = "normal_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename M, typename S>
      static void check_sizes(const Y& y, const M& mu, const S& sigma) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                               "Scale parameter", sigma);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_not_nan(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_finite(function, "Location parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_positive(function, "Scale parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* mu = c.v[1];
            const double* sigma = c.v[2];
            double sum_y_scaled_sq = 0.0;
            for (int i = 0; i < n; ++i) {
                  const double inv_sigma = 1.0 / sigma[i];
                  const double y_scaled = (y[i] - mu[i]) * inv_sigma;
                  const double y_scaled_sq = y_scaled * y_scaled;
                  sum_y_scaled_sq += y_scaled_sq;
                  const double scaled_diff = inv_sigma * y_scaled;
                  if constexpr ((V & 1) != 0) c.d[0][i] = -scaled_diff;
                  if constexpr ((V & 2) != 0) c.d[1][i] = scaled_diff;
                  if constexpr ((V & 4) != 0) c.d[2][i] = inv_sigma * y_scaled_sq - inv_sigma;
            }
            double logp = -0.5 * sum_y_scaled_sq;
            if constexpr (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
            if constexpr (!propto || (V & 4) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 4) != 0>(n, [&](int i) { return std::log(sigma[i]); });
            }
            return logp;

      }

};

////
//// ---- std_normal_lpdf(y): prim/prob/std_normal_lpdf.hpp 30-63 ----------------------------------------------
////
struct kernel_std_normal_lpdf : nico_density_elementwise_kernel<kernel_std_normal_lpdf> {

      static constexpr const char* function = "std_normal_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y>
      static void check_sizes(const Y& y) {}
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_not_nan(function, "Random variable", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            double logp = 0.0;
            for (int i = 0; i < n; ++i) {
                  logp += y[i] * y[i];
                  if constexpr ((V & 1) != 0) c.d[0][i] = -y[i];
            }
            logp *= -0.5;
            if constexpr (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
            return logp;

      }

};

////
//// ---- student_t_lpdf(y | nu, mu, sigma): prim/prob/student_t_lpdf.hpp 56-151 ------------------------------
////
struct kernel_student_t_lpdf : nico_density_elementwise_kernel<kernel_student_t_lpdf> {

      static constexpr const char* function = "student_t_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename N, typename M, typename S>
      static void check_sizes(const Y& y, const N& nu, const M& mu, const S& sigma) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu,
                                               "Location parameter", mu, "Scale parameter", sigma);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_not_nan(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Degrees of freedom parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_finite(function, "Location parameter", v);
            });
            nico_density_values<S, 3>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Scale parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* nu = c.v[1];
            const double* mu = c.v[2];
            const double* sigma = c.v[3];
            //// (digamma of a scalar nu once)
            double digamma_difference_of_scalar_nu = 0.0;
            if constexpr ((V & 2) != 0 && (S & 2) != 0) {
                  const double half_nu = 0.5 * nu[0];
                  digamma_difference_of_scalar_nu = stan::math::digamma(half_nu + 0.5)
                                                    - stan::math::digamma(half_nu);
            }
            double logp = 0.0;
            for (int i = 0; i < n; ++i) {
                  const double half_nu = 0.5 * nu[i];
                  const double y_scaled = (y[i] - mu[i]) / sigma[i];
                  const double square_y_scaled = y_scaled * y_scaled;
                  const double square_y_scaled_over_nu = square_y_scaled / nu[i];
                  const double log1p_val = stan::math::log1p(square_y_scaled_over_nu);
                  logp -= (half_nu + 0.5) * log1p_val;
                  if constexpr ((V & 1) != 0 || (V & 4) != 0) {
                        const double square_sigma = sigma[i] * sigma[i];
                        const double deriv_y_mu = (nu[i] + 1) * (y[i] - mu[i])
                                                  / ((1 + square_y_scaled_over_nu) * square_sigma * nu[i]);
                        if constexpr ((V & 1) != 0) c.d[0][i] = -deriv_y_mu;
                        if constexpr ((V & 4) != 0) c.d[2][i] = deriv_y_mu;
                  }
                  if constexpr ((V & 2) != 0 || (V & 8) != 0) {
                        const double rep_deriv = (nu[i] + 1) * square_y_scaled_over_nu
                                                 / (1 + square_y_scaled_over_nu) - 1;
                        if constexpr ((V & 2) != 0) {
                              const double digamma_difference
                                  = (S & 2) != 0 ? digamma_difference_of_scalar_nu
                                                 : stan::math::digamma(half_nu + 0.5)
                                                       - stan::math::digamma(half_nu);
                              c.d[1][i] = 0.5 * (digamma_difference - log1p_val + rep_deriv / nu[i]);
                        }
                        if constexpr ((V & 8) != 0) c.d[3][i] = rep_deriv / sigma[i];
                  }
            }
            if constexpr (!propto) logp -= stan::math::LOG_SQRT_PI * n;
            if constexpr (!propto || (V & 2) != 0) {
                  logp += nico_density_sum_over_rows<(S & 2) != 0>(n, [&](int i) {
                        const double half_nu = 0.5 * nu[i];
                        return stan::math::lgamma(half_nu + 0.5) - stan::math::lgamma(half_nu)
                               - 0.5 * std::log(nu[i]);
                  });
            }
            if constexpr (!propto || (V & 8) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 8) != 0>(n, [&](int i) { return std::log(sigma[i]); });
            }
            return logp;

      }

};

////
//// ---- exponential_lpdf(y | beta): prim/prob/exponential_lpdf.hpp 49-102 -----------------------------------
////
struct kernel_exponential_lpdf : nico_density_elementwise_kernel<kernel_exponential_lpdf> {

      static constexpr const char* function = "exponential_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename B>
      static void check_sizes(const Y& y, const B& beta) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Inverse scale parameter", beta);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_nonnegative(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Inverse scale parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* beta = c.v[1];
            double logp = 0.0;
            if constexpr (!propto || (V & 2) != 0) {
                  logp = nico_density_sum_over_rows<(S & 2) != 0>(n, [&](int i) { return std::log(beta[i]); });
            }
            double sum_beta_y = 0.0;
            for (int i = 0; i < n; ++i) {
                  sum_beta_y += beta[i] * y[i];
                  if constexpr ((V & 1) != 0) c.d[0][i] = -beta[i];
                  if constexpr ((V & 2) != 0) c.d[1][i] = 1.0 / beta[i] - y[i];
            }
            logp -= sum_beta_y;
            return logp;

      }

};

////
//// ---- lognormal_lpdf(y | mu, sigma): prim/prob/lognormal_lpdf.hpp 24-104 ----------------------------------
////
struct kernel_lognormal_lpdf : nico_density_elementwise_kernel<kernel_lognormal_lpdf> {

      static constexpr const char* function = "lognormal_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename M, typename S>
      static void check_sizes(const Y& y, const M& mu, const S& sigma) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                               "Scale parameter", sigma);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_nonnegative(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_finite(function, "Location parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Scale parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* mu = c.v[1];
            const double* sigma = c.v[2];
            //// (a row with y = 0: Stan's LOG_ZERO for the whole density, no partials)
            for (int i = 0; i < n; ++i) {
                  if (y[i] == 0) log_zero = true;
            }
            double sum_square = 0.0;
            for (int i = 0; i < n; ++i) {
                  const double inv_sigma = 1.0 / sigma[i];
                  const double inv_sigma_sq = inv_sigma * inv_sigma;
                  const double log_y = std::log(y[i]);
                  const double logy_m_mu = log_y - mu[i];
                  sum_square += logy_m_mu * logy_m_mu * inv_sigma_sq;
                  const double logy_m_mu_div_sigma = logy_m_mu * inv_sigma_sq;
                  if constexpr ((V & 1) != 0) c.d[0][i] = -(1 + logy_m_mu_div_sigma) / y[i];
                  if constexpr ((V & 2) != 0) c.d[1][i] = logy_m_mu_div_sigma;
                  if constexpr ((V & 4) != 0) c.d[2][i] = (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma;
            }
            //// (Stan keeps the constant at every propto)
            double logp = n * stan::math::NEG_LOG_SQRT_TWO_PI - 0.5 * sum_square;
            if constexpr (!propto || (V & 4) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 4) != 0>(n, [&](int i) { return std::log(sigma[i]); });
            }
            if constexpr (!propto || (V & 1) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 1) != 0>(n, [&](int i) { return std::log(y[i]); });
            }
            return logp;

      }

};

////
//// ---- weibull_lpdf(y | alpha, sigma): prim/prob/weibull_lpdf.hpp 33-117 -----------------------------------
////
struct kernel_weibull_lpdf : nico_density_elementwise_kernel<kernel_weibull_lpdf> {

      static constexpr const char* function = "weibull_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename A, typename S>
      static void check_sizes(const Y& y, const A& alpha, const S& sigma) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha,
                                               "Scale parameter", sigma);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_finite(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Shape parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Scale parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* alpha = c.v[1];
            const double* sigma = c.v[2];
            //// (a row with y < 0: Stan's LOG_ZERO for the whole density)
            for (int i = 0; i < n; ++i) {
                  if (y[i] < 0) log_zero = true;
            }
            double logp = 0.0;
            for (int i = 0; i < n; ++i) {
                  const double log_y = std::log(y[i]);
                  const double log_sigma = std::log(sigma[i]);
                  const double inv_sigma = 1.0 / sigma[i];
                  const double y_div_sigma_pow_alpha = std::pow(y[i] * inv_sigma, alpha[i]);
                  logp -= y_div_sigma_pow_alpha;
                  if constexpr (!propto || (V & 1) != 0 || (V & 2) != 0) logp += (alpha[i] - 1.0) * log_y;
                  if constexpr (!propto || (V & 2) != 0 || (V & 4) != 0) logp -= alpha[i] * log_sigma;
                  if constexpr ((V & 1) != 0) c.d[0][i] = (alpha[i] * (1 - y_div_sigma_pow_alpha) - 1.0) / y[i];
                  if constexpr ((V & 2) != 0) {
                        c.d[1][i] = 1.0 / alpha[i] + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma);
                  }
                  if constexpr ((V & 4) != 0) c.d[2][i] = alpha[i] * inv_sigma * (y_div_sigma_pow_alpha - 1.0);
            }
            if constexpr (!propto || (V & 2) != 0) {
                  logp += nico_density_sum_over_rows<(S & 2) != 0>(n, [&](int i) { return std::log(alpha[i]); });
            }
            return logp;

      }

};

////
//// ---- inv_gamma_lpdf(y | alpha, beta): prim/prob/inv_gamma_lpdf.hpp 40-121 --------------------------------
////
struct kernel_inv_gamma_lpdf : nico_density_elementwise_kernel<kernel_inv_gamma_lpdf> {

      static constexpr const char* function = "inv_gamma_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename A, typename B>
      static void check_sizes(const Y& y, const A& alpha, const B& beta) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha,
                                               "Scale parameter", beta);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_not_nan(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Shape parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Scale parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* alpha = c.v[1];
            const double* beta = c.v[2];
            //// (a row with y <= 0: Stan's LOG_ZERO for the whole density)
            for (int i = 0; i < n; ++i) {
                  if (y[i] <= 0) log_zero = true;
            }
            double logp = 0.0;
            if constexpr (!propto || (V & 2) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 2) != 0>(n, [&](int i) {
                        return stan::math::lgamma(alpha[i]);
                  });
            }
            for (int i = 0; i < n; ++i) {
                  const double log_y = std::log(y[i]);
                  if constexpr (!propto || (V & 2) != 0 || (V & 4) != 0) {
                        const double log_beta = std::log(beta[i]);
                        logp += alpha[i] * log_beta;
                        if constexpr ((V & 2) != 0) c.d[1][i] = log_beta - stan::math::digamma(alpha[i]) - log_y;
                  }
                  if constexpr (!propto || (V & 1) != 0 || (V & 2) != 0) logp -= (alpha[i] + 1.0) * log_y;
                  if constexpr (!propto || (V & 1) != 0 || (V & 4) != 0) {
                        const double inv_y = 1.0 / y[i];
                        logp -= beta[i] * inv_y;
                        if constexpr ((V & 1) != 0) c.d[0][i] = (beta[i] * inv_y - alpha[i] - 1) * inv_y;
                        if constexpr ((V & 4) != 0) c.d[2][i] = alpha[i] / beta[i] - inv_y;
                  }
            }
            return logp;

      }

};

////
//// ---- uniform_lpdf(y | alpha, beta): prim/prob/uniform_lpdf.hpp 43-120 ------------------------------------
////
struct kernel_uniform_lpdf : nico_density_elementwise_kernel<kernel_uniform_lpdf> {

      static constexpr const char* function = "uniform_lpdf";
      static constexpr bool size_zero_first = false;

      template <typename Y, typename A, typename B>
      static void check_sizes(const Y& y, const A& alpha, const B& beta) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "Lower bound parameter", alpha,
                                               "Upper bound parameter", beta);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_not_nan(function, "Random variable", v);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_finite(function, "Lower bound parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_finite(function, "Upper bound parameter", v);
            });
            //// (beta > alpha row by row; both scalars: once)
            const int m = (S & 6) == 6 ? 1 : c.n;
            for (int i = 0; i < m; ++i) {
                  stan::math::check_greater(function, "Upper bound parameter", c.v[2][(S & 4) != 0 ? 0 : i],
                                            c.v[1][(S & 2) != 0 ? 0 : i]);
            }

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* alpha = c.v[1];
            const double* beta = c.v[2];
            //// (a row outside [alpha, beta]: Stan's LOG_ZERO for the whole density)
            for (int i = 0; i < n; ++i) {
                  if (y[i] < alpha[i] || beta[i] < y[i]) log_zero = true;
            }
            double logp = 0.0;
            if constexpr (!propto || (V & 2) != 0 || (V & 4) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 2) != 0 && (S & 4) != 0>(n, [&](int i) {
                        return std::log(beta[i] - alpha[i]);
                  });
            }
            for (int i = 0; i < n; ++i) {
                  const double inv_beta_minus_alpha = 1.0 / (beta[i] - alpha[i]);
                  if constexpr ((V & 1) != 0) c.d[0][i] = 0.0;
                  if constexpr ((V & 2) != 0) c.d[1][i] = inv_beta_minus_alpha;
                  if constexpr ((V & 4) != 0) c.d[2][i] = -inv_beta_minus_alpha;
            }
            return logp;

      }

};

////
//// ---- beta_lpdf(y | alpha, beta): prim/prob/beta_lpdf.hpp 42-135 ------------------------------------------
////
struct kernel_beta_lpdf : nico_density_elementwise_kernel<kernel_beta_lpdf> {

      static constexpr const char* function = "beta_lpdf";
      static constexpr bool size_zero_first = true;

      template <typename Y, typename A, typename B>
      static void check_sizes(const Y& y, const A& alpha, const B& beta) {

            stan::math::check_consistent_sizes(function, "Random variable", y, "First shape parameter", alpha,
                                               "Second shape parameter", beta);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "First shape parameter", v);
            });
            nico_density_values<S, 2>(c, [](const auto& v) {
                  stan::math::check_positive_finite(function, "Second shape parameter", v);
            });
            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_bounded(function, "Random variable", v, 0, 1);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            const int n = c.n;
            const double* y = c.v[0];
            const double* alpha = c.v[1];
            const double* beta = c.v[2];
            double logp = 0.0;
            if constexpr (!propto || (V & 2) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 2) != 0>(n, [&](int i) {
                        return stan::math::lgamma(alpha[i]);
                  });
            }
            if constexpr (!propto || (V & 4) != 0) {
                  logp -= nico_density_sum_over_rows<(S & 4) != 0>(n, [&](int i) {
                        return stan::math::lgamma(beta[i]);
                  });
            }
            for (int i = 0; i < n; ++i) {
                  const double log_y = std::log(y[i]);
                  const double log1m_y = stan::math::log1m(y[i]);
                  if constexpr (!propto || (V & 1) != 0 || (V & 2) != 0) logp += (alpha[i] - 1.0) * log_y;
                  if constexpr (!propto || (V & 1) != 0 || (V & 4) != 0) logp += (beta[i] - 1.0) * log1m_y;
                  if constexpr ((V & 1) != 0) c.d[0][i] = (alpha[i] - 1) / y[i] + (beta[i] - 1) / (y[i] - 1);
                  if constexpr (!propto || (V & 2) != 0 || (V & 4) != 0) {
                        const double alpha_beta = alpha[i] + beta[i];
                        logp += stan::math::lgamma(alpha_beta);
                        if constexpr ((V & 2) != 0 || (V & 4) != 0) {
                              const double digamma_alpha_beta = stan::math::digamma(alpha_beta);
                              if constexpr ((V & 2) != 0) {
                                    c.d[1][i] = log_y + digamma_alpha_beta - stan::math::digamma(alpha[i]);
                              }
                              if constexpr ((V & 4) != 0) {
                                    c.d[2][i] = log1m_y + digamma_alpha_beta - stan::math::digamma(beta[i]);
                              }
                        }
                  }
            }
            return logp;

      }

};

////
//// ---- bernoulli_logit_lpmf(n | theta): prim/prob/bernoulli_logit_lpmf.hpp 30-90 ---------------------------
////
struct kernel_bernoulli_logit_lpmf : nico_density_elementwise_kernel<kernel_bernoulli_logit_lpmf> {

      static constexpr const char* function = "bernoulli_logit_lpmf";
      static constexpr bool size_zero_first = true;

      template <typename N, typename T>
      static void check_sizes(const N& n, const T& theta) {

            stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);

      }
      template <int S>
      static void check(const density_chunk& c) {

            nico_density_values<S, 0>(c, [](const auto& v) {
                  stan::math::check_bounded(function, "n", v, 0, 1);
            });
            nico_density_values<S, 1>(c, [](const auto& v) {
                  stan::math::check_not_nan(function, "Logit transformed probability parameter", v);
            });

      }
      template <bool propto, int V, int S>
      static double lp(density_chunk& c, bool& log_zero) {

            constexpr double cutoff = 20.0;
            const int n = c.n;
            const double* y = c.v[0];
            const double* theta = c.v[1];
            double logp = 0.0;
            for (int i = 0; i < n; ++i) {
                  const double sign = 2 * y[i] - 1;
                  const double ntheta = sign * theta[i];
                  const double exp_m_ntheta = std::exp(-ntheta);
                  logp += ntheta > cutoff ? -exp_m_ntheta
                                          : (ntheta < -cutoff ? ntheta : -std::log1p(exp_m_ntheta));
                  if constexpr ((V & 2) != 0) {
                        const double inner = exp_m_ntheta / (exp_m_ntheta + 1);
                        c.d[1][i] = ntheta > cutoff ? -exp_m_ntheta : (ntheta >= -cutoff ? sign * inner : sign);
                  }
            }
            return logp;

      }

};

////
//// ---- The ordered logistic of one row: its log probability, and d1, d2 when they are needed ------------------
//// (prim/prob/ordered_logistic_lpmf.hpp 132-197; the same lines in ordered_logistic_glm_lpmf.hpp 109-206)
////
inline double nico_density_ordered_logistic_row(double location,
                                                int category,
                                                int K,
                                                const double* cuts,
                                                bool with_derivatives,
                                                double& d1,
                                                double& d2) {

      const double cuts_y1 = category != K ? cuts[category - 1] : INFINITY;
      const double cuts_y2 = category != 1 ? cuts[category - 2] : -INFINITY;
      const double cut2 = location - cuts_y2;
      const double cut1 = location - cuts_y1;
      const double m_log_1p_exp_cut1 = (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(std::exp(-std::abs(cut1)));
      const double m_log_1p_exp_m_cut2 = (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(std::exp(-std::abs(cut2)));
      double logp;
      if (category == 1) {
            logp = m_log_1p_exp_cut1;
      } else if (category == K) {
            logp = m_log_1p_exp_m_cut2;
      } else {
            logp = m_log_1p_exp_m_cut2 + stan::math::log1m_exp(cut1 - cut2) + m_log_1p_exp_cut1;
      }
      if (with_derivatives) {
            const double exp_m_cut1 = std::exp(-cut1);
            const double exp_m_cut2 = std::exp(-cut2);
            const double exp_cuts_diff = std::exp(cuts_y2 - cuts_y1);
            d1 = (cut2 > 0 ? exp_m_cut2 / (1 + exp_m_cut2) : 1 / (1 + std::exp(cut2)))
                 - exp_cuts_diff / (exp_cuts_diff - 1);
            d2 = 1 / (1 - exp_cuts_diff) - (cut1 > 0 ? exp_m_cut1 / (1 + exp_m_cut1) : 1 / (1 + std::exp(cut1)));
      }
      return logp;

}

////
//// ---- A shared vector (a GLM's coefficients, the cut-points): its values, and its leaf when it is var --------
////
struct nico_density_shared_vector {

      int K = 0;
      double* values = nullptr;
      nico_density_var_leaf* var_leaf = nullptr;

};

template <typename T>
inline nico_density_shared_vector nico_density_shared_vector_of(const T& v) {

      nico_density_shared_vector out;
      const auto& v_ref = stan::math::to_ref(v);
      out.K = static_cast<int>(v_ref.size());
      out.values = nico_arena_array<double>(out.K);
      for (int k = 0; k < out.K; ++k) out.values[k] = stan::math::value_of(v_ref.coeff(k));
      if constexpr (nico_density_shared_vector_kind<T>() == density_var_rows) {
            out.var_leaf = nico_arena_new<nico_density_var_leaf>(out.K, 1, out.K);
            nico_density_fill_varis(v_ref, out.var_leaf->varis_);
      }
      return out;

}

////
//// ---- ordered_logistic_lpmf(y | lambda, c), one cut-point vector: prim/prob/ordered_logistic_lpmf.hpp 70-198 -
////
struct kernel_ordered_logistic_lpmf {

      static constexpr const char* function = "ordered_logistic";

      template <bool propto, typename Y, typename L, typename C>
      static var call(const Y& y, const L& lambda, const C& c) {

            constexpr bool lambda_is_var = nico_density_is_var_v<L>;
            const int N = static_cast<int>(stan::math::size(lambda));
            stan::math::check_consistent_sizes(function, "Integers", y, "Locations", lambda);
            const pieces_t pieces = nico_pieces_of(N);
            const int capacity = pieces.max_size > 0 ? pieces.max_size : 1;
            node* lambda_node = nico_density_node(lambda, N, capacity);
            node* y_node = nico_density_node(y, N, capacity);
            if (N == 0) return var(0.0);
            node* const evaluated[2] = {lambda_node, y_node};
            const nico_workspace_scope workspace(evaluated, 2);
            //// (the cut-points: Stan's checks once, before the rows)
            const nico_density_shared_vector cuts = nico_density_shared_vector_of(c);
            const int K = cuts.K + 1;
            const vector_d_cmap cuts_values(cuts.values, cuts.K);
            stan::math::check_ordered(function, "Cut-points", cuts_values);
            if (K > 1) {
                  if (K > 2) stan::math::check_finite(function, "Final cut-point", cuts.values[K - 2]);
                  stan::math::check_finite(function, "First cut-point", cuts.values[0]);
            }
            std::vector<leaf*> leaves;
            if (lambda_is_var) lambda_node->collect_leaves(leaves);
            if (cuts.var_leaf != nullptr) leaves.push_back(cuts.var_leaf);
            for (leaf* l : leaves) l->zero_partials();
            const bool with_derivatives = lambda_is_var || cuts.var_leaf != nullptr;
            double* lambda_derivative = nico_arena_array<double>(capacity);
            double total = 0.0;
            for (int p = 0; p < pieces.n_pieces; ++p) {

                  const int b = pieces.begin[p];
                  const int n = pieces.size[p];
                  lambda_node->forward(b, n);
                  y_node->forward(b, n);
                  stan::math::check_finite(function, "Location parameter", vector_d_cmap(lambda_node->val_, n));
                  stan::math::check_bounded(function, "Random variable", vector_d_cmap(y_node->val_, n), 1, K);
                  for (int i = 0; i < n; ++i) {
                        const int category = static_cast<int>(y_node->val_[i]);
                        double d1 = 0.0;
                        double d2 = 0.0;
                        total += nico_density_ordered_logistic_row(lambda_node->val_[i], category, K, cuts.values,
                                                                   with_derivatives, d1, d2);
                        if (!with_derivatives) continue;
                        lambda_derivative[i] = d1 - d2;
                        if (cuts.var_leaf != nullptr) {
                              if (category != K) cuts.var_leaf->partials_[category - 1] += d2;
                              if (category != 1) cuts.var_leaf->partials_[category - 2] -= d1;
                        }
                  }
                  if (lambda_is_var) {
                        vector_d_map(lambda_node->grad_, n) = vector_d_map(lambda_derivative, n);
                        lambda_node->backward(b, n);
                  }

            }
            return nico_density_scalar_node(total, leaves);

      }

};

////
//// ---- The rows of a GLM's x: a data matrix read in place (copied if not contiguous), or a var matrix ---------
////
struct nico_density_glm_x {

      int R = 0;
      int K = 0;
      const double* data = nullptr;
      Eigen::Index outer_stride = 0;
      nico_density_var_leaf* var_leaf = nullptr;
      double* chunk_values = nullptr;

      Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> rows(int b, int n) {

            if (var_leaf == nullptr) {
                  return Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
                      data + b, n, K, Eigen::OuterStride<>(outer_stride));
            }
            for (int k = 0; k < K; ++k) {
                  for (int i = 0; i < n; ++i) chunk_values[k * n + i] = var_leaf->varis_[k * R + b + i]->val_;
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(chunk_values, n, K,
                                                                               Eigen::OuterStride<>(n));

      }
      //// the partials of rows b .. b + n - 1 of a var x: g_i times the coefficients
      void add_partials(int b, int n, const double* g, const double* beta) {

            for (int k = 0; k < K; ++k) {
                  double* partials = var_leaf->partials_ + k * R + b;
                  for (int i = 0; i < n; ++i) partials[i] += g[i] * beta[k];
            }

      }

};

template <typename T>
inline nico_density_glm_x nico_density_glm_x_of(const T& x, int capacity) {

      using D = std::decay_t<T>;
      nico_density_glm_x out;
      out.R = static_cast<int>(x.rows());
      out.K = static_cast<int>(x.cols());
      if constexpr (nico_density_matrix_kind<D>() == density_var_rows) {
            out.var_leaf = nico_arena_new<nico_density_var_leaf>(out.R, 1, out.R * out.K);
            nico_density_fill_varis(x, out.var_leaf->varis_);
            out.chunk_values = nico_arena_array<double>(capacity * out.K);
      } else if constexpr (nico_density_is_contiguous<D>() && !static_cast<bool>(D::Flags & Eigen::RowMajorBit)) {
            out.data = x.data();
            out.outer_stride = x.outerStride();
      } else {
            double* copy = nico_arena_array<double>(out.R * out.K);
            for (int k = 0; k < out.K; ++k) {
                  for (int i = 0; i < out.R; ++i) copy[k * out.R + i] = static_cast<double>(x.coeff(i, k));
            }
            out.data = copy;
            out.outer_stride = out.R;
      }
      return out;

}

//// the leaves of a GLM, zeroed
inline std::vector<leaf*> nico_density_glm_leaves(node* const* row_nodes,
                                                  const bool* row_node_is_var,
                                                  int n_row_nodes,
                                                  nico_density_glm_x& x,
                                                  const nico_density_shared_vector* shared,
                                                  int n_shared) {

      std::vector<leaf*> leaves;
      for (int a = 0; a < n_row_nodes; ++a) {
            if (row_node_is_var[a]) row_nodes[a]->collect_leaves(leaves);
      }
      if (x.var_leaf != nullptr) leaves.push_back(x.var_leaf);
      for (int s = 0; s < n_shared; ++s) {
            if (shared[s].var_leaf != nullptr) leaves.push_back(shared[s].var_leaf);
      }
      for (leaf* l : leaves) l->zero_partials();
      return leaves;

}

//// the check of a GLM's x when its linear predictor is not finite: every row, chunk by chunk
inline void nico_density_glm_check_x(const char* function, nico_density_glm_x& x, const pieces_t& pieces) {

      for (int p = 0; p < pieces.n_pieces; ++p) {
            const Eigen::Matrix<double, -1, -1> rows = x.rows(pieces.begin[p], pieces.size[p]);
            stan::math::check_finite(function, "Matrix of independent variables", rows);
      }

}

////
//// ---- poisson_log_glm_lpmf(y | x, alpha, beta): prim/prob/poisson_log_glm_lpmf.hpp 51-163 ------------------
////
struct kernel_poisson_log_glm_lpmf {

      static constexpr const char* function = "poisson_log_glm_lpmf";

      template <bool propto, typename Y, typename X, typename A, typename B>
      static var call(const Y& y, const X& x_in, const A& alpha, const B& beta_in) {

            constexpr bool alpha_is_var = nico_density_is_var_v<A>;
            const int R = static_cast<int>(x_in.rows());
            stan::math::check_consistent_size(function, "Vector of dependent variables", y, R);
            stan::math::check_consistent_size(function, "Weight vector", beta_in, x_in.cols());
            stan::math::check_consistent_size(function, "Vector of intercepts", alpha, R);
            stan::math::check_nonnegative(function, "Vector of dependent variables", y);
            if (stan::math::size_zero(y)) return var(0.0);
            const pieces_t pieces = nico_pieces_of(R);
            const int capacity = pieces.max_size > 0 ? pieces.max_size : 1;
            nico_density_glm_x x = nico_density_glm_x_of(x_in, capacity);
            const nico_density_shared_vector beta = nico_density_shared_vector_of(beta_in);
            node* alpha_node = nico_density_node(alpha, R, capacity);
            node* y_node = nico_density_node(y, R, capacity);
            node* const evaluated[2] = {alpha_node, y_node};
            const nico_workspace_scope workspace(evaluated, 2);
            const bool is_var[1] = {alpha_is_var};
            std::vector<leaf*> leaves = nico_density_glm_leaves(&alpha_node, is_var, 1, x, &beta, 1);
            double* theta = nico_arena_array<double>(capacity);
            double* theta_derivative = nico_arena_array<double>(capacity);
            const vector_d_cmap beta_values(beta.values, beta.K);
            double total = 0.0;
            double theta_derivative_sum = 0.0;
            for (int p = 0; p < pieces.n_pieces; ++p) {

                  const int b = pieces.begin[p];
                  const int n = pieces.size[p];
                  const auto x_rows = x.rows(b, n);
                  alpha_node->forward(b, n);
                  y_node->forward(b, n);
                  vector_d_map(theta, n).noalias() = x_rows * beta_values;
                  vector_d_map(theta, n) += vector_d_cmap(alpha_node->val_, n);
                  for (int i = 0; i < n; ++i) {
                        const double exp_theta = std::exp(theta[i]);
                        theta_derivative[i] = y_node->val_[i] - exp_theta;
                        theta_derivative_sum += theta_derivative[i];
                        if constexpr (!propto) total -= stan::math::lgamma(y_node->val_[i] + 1);
                        total += y_node->val_[i] * theta[i] - exp_theta;
                  }
                  if (beta.var_leaf != nullptr) {
                        vector_d_map(beta.var_leaf->partials_, beta.K).noalias()
                            += x_rows.transpose() * vector_d_cmap(theta_derivative, n);
                  }
                  if (x.var_leaf != nullptr) x.add_partials(b, n, theta_derivative, beta.values);
                  if (alpha_is_var) {
                        vector_d_map(alpha_node->grad_, n) = vector_d_map(theta_derivative, n);
                        alpha_node->backward(b, n);
                  }

            }
            //// (Stan's checks when the derivatives are not finite: the weights, the intercepts, the predictor)
            if (!std::isfinite(theta_derivative_sum)) {
                  stan::math::check_finite(function, "Weight vector", beta_values);
                  for (int p = 0; p < pieces.n_pieces; ++p) {
                        alpha_node->forward(pieces.begin[p], pieces.size[p]);
                        stan::math::check_finite(function, "Intercept",
                                                 vector_d_cmap(alpha_node->val_, pieces.size[p]));
                  }
                  for (int p = 0; p < pieces.n_pieces; ++p) {
                        const int b = pieces.begin[p];
                        const int n = pieces.size[p];
                        alpha_node->forward(b, n);
                        vector_d_map(theta, n).noalias() = x.rows(b, n) * beta_values;
                        vector_d_map(theta, n) += vector_d_cmap(alpha_node->val_, n);
                        stan::math::check_finite(function, "Matrix of independent variables",
                                                 vector_d_cmap(theta, n));
                  }
            }
            return nico_density_scalar_node(total, leaves);

      }

};

////
//// ---- bernoulli_logit_glm_lpmf(y | x, alpha, beta): prim/prob/bernoulli_logit_glm_lpmf.hpp 49-167 ----------
////
struct kernel_bernoulli_logit_glm_lpmf {

      static constexpr const char* function = "bernoulli_logit_glm_lpmf";

      template <bool propto, typename Y, typename X, typename A, typename B>
      static var call(const Y& y, const X& x_in, const A& alpha, const B& beta_in) {

            constexpr double cutoff = 20.0;
            constexpr bool alpha_is_var = nico_density_is_var_v<A>;
            const int R = static_cast<int>(x_in.rows());
            stan::math::check_consistent_size(function, "Vector of dependent variables", y, R);
            stan::math::check_consistent_size(function, "Weight vector", beta_in, x_in.cols());
            stan::math::check_consistent_size(function, "Vector of intercepts", alpha, R);
            if (stan::math::size_zero(y)) return var(0.0);
            stan::math::check_bounded(function, "Vector of dependent variables", y, 0, 1);
            const pieces_t pieces = nico_pieces_of(R);
            const int capacity = pieces.max_size > 0 ? pieces.max_size : 1;
            nico_density_glm_x x = nico_density_glm_x_of(x_in, capacity);
            const nico_density_shared_vector beta = nico_density_shared_vector_of(beta_in);
            node* alpha_node = nico_density_node(alpha, R, capacity);
            node* y_node = nico_density_node(y, R, capacity);
            node* const evaluated[2] = {alpha_node, y_node};
            const nico_workspace_scope workspace(evaluated, 2);
            const bool is_var[1] = {alpha_is_var};
            std::vector<leaf*> leaves = nico_density_glm_leaves(&alpha_node, is_var, 1, x, &beta, 1);
            double* ytheta = nico_arena_array<double>(capacity);
            double* theta_derivative = nico_arena_array<double>(capacity);
            const vector_d_cmap beta_values(beta.values, beta.K);
            double total = 0.0;
            for (int p = 0; p < pieces.n_pieces; ++p) {

                  const int b = pieces.begin[p];
                  const int n = pieces.size[p];
                  const auto x_rows = x.rows(b, n);
                  alpha_node->forward(b, n);
                  y_node->forward(b, n);
                  vector_d_map(ytheta, n).noalias() = x_rows * beta_values;
                  for (int i = 0; i < n; ++i) {
                        const double sign = 2 * y_node->val_[i] - 1;
                        ytheta[i] = sign * (ytheta[i] + alpha_node->val_[i]);
                        const double exp_m_ytheta = std::exp(-ytheta[i]);
                        const double log_term = -std::log1p(exp_m_ytheta);
                        const double low_term = ytheta[i] < -cutoff ? ytheta[i] : log_term;
                        total += ytheta[i] > cutoff ? -exp_m_ytheta : low_term;
                        const double inner = sign * exp_m_ytheta / (exp_m_ytheta + 1);
                        theta_derivative[i] = ytheta[i] > cutoff ? -exp_m_ytheta
                                                                 : (ytheta[i] < -cutoff ? sign * 1.0 : inner);
                  }
                  if (beta.var_leaf != nullptr) {
                        vector_d_map(beta.var_leaf->partials_, beta.K).noalias()
                            += x_rows.transpose() * vector_d_cmap(theta_derivative, n);
                  }
                  if (x.var_leaf != nullptr) x.add_partials(b, n, theta_derivative, beta.values);
                  if (alpha_is_var) {
                        vector_d_map(alpha_node->grad_, n) = vector_d_map(theta_derivative, n);
                        alpha_node->backward(b, n);
                  }

            }
            //// (Stan's checks when the log density is not finite: the weights, the intercepts, the predictor)
            if (!std::isfinite(total)) {
                  stan::math::check_finite(function, "Weight vector", beta_values);
                  for (int p = 0; p < pieces.n_pieces; ++p) {
                        alpha_node->forward(pieces.begin[p], pieces.size[p]);
                        stan::math::check_finite(function, "Intercept",
                                                 vector_d_cmap(alpha_node->val_, pieces.size[p]));
                  }
                  for (int p = 0; p < pieces.n_pieces; ++p) {
                        const int b = pieces.begin[p];
                        const int n = pieces.size[p];
                        alpha_node->forward(b, n);
                        y_node->forward(b, n);
                        vector_d_map(ytheta, n).noalias() = x.rows(b, n) * beta_values;
                        for (int i = 0; i < n; ++i) {
                              ytheta[i] = (2 * y_node->val_[i] - 1) * (ytheta[i] + alpha_node->val_[i]);
                        }
                        stan::math::check_finite(function, "Matrix of independent variables",
                                                 vector_d_cmap(ytheta, n));
                  }
            }
            return nico_density_scalar_node(total, leaves);

      }

};

////
//// ---- ordered_logistic_glm_lpmf(y | x, beta, cuts): prim/prob/ordered_logistic_glm_lpmf.hpp 46-210 ---------
////
struct kernel_ordered_logistic_glm_lpmf {

      static constexpr const char* function = "ordered_logistic_glm_lpmf";

      template <bool propto, typename Y, typename X, typename B, typename C>
      static var call(const Y& y, const X& x_in, const B& beta_in, const C& cuts_in) {

            const int R = static_cast<int>(x_in.rows());
            stan::math::check_consistent_size(function, "Vector of dependent variables", y, R);
            stan::math::check_consistent_size(function, "Weight vector", beta_in, x_in.cols());
            const nico_density_shared_vector cuts = nico_density_shared_vector_of(cuts_in);
            const int N_classes = cuts.K + 1;
            const vector_d_cmap cuts_values(cuts.values, cuts.K);
            stan::math::check_bounded(function, "Vector of dependent variables", y, 1, N_classes);
            stan::math::check_ordered(function, "Cut-points", cuts_values);
            if (N_classes > 1) {
                  if (N_classes > 2) {
                        stan::math::check_finite(function, "Final cut-point", cuts.values[N_classes - 2]);
                  }
                  stan::math::check_finite(function, "First cut-point", cuts.values[0]);
            }
            if (stan::math::size_zero(y) || cuts.K == 0) return var(0.0);
            const pieces_t pieces = nico_pieces_of(R);
            const int capacity = pieces.max_size > 0 ? pieces.max_size : 1;
            nico_density_glm_x x = nico_density_glm_x_of(x_in, capacity);
            const nico_density_shared_vector beta = nico_density_shared_vector_of(beta_in);
            node* y_node = nico_density_node(y, R, capacity);
            const nico_workspace_scope workspace(y_node);
            const nico_density_shared_vector shared[2] = {beta, cuts};
            std::vector<leaf*> leaves = nico_density_glm_leaves(nullptr, nullptr, 0, x, shared, 2);
            double* location = nico_arena_array<double>(capacity);
            double* location_derivative = nico_arena_array<double>(capacity);
            const vector_d_cmap beta_values(beta.values, beta.K);
            double total = 0.0;
            double location_sum = 0.0;
            for (int p = 0; p < pieces.n_pieces; ++p) {

                  const int b = pieces.begin[p];
                  const int n = pieces.size[p];
                  const auto x_rows = x.rows(b, n);
                  y_node->forward(b, n);
                  vector_d_map(location, n).noalias() = x_rows * beta_values;
                  for (int i = 0; i < n; ++i) {
                        location_sum += location[i];
                        const int category = static_cast<int>(y_node->val_[i]);
                        double d1 = 0.0;
                        double d2 = 0.0;
                        total += nico_density_ordered_logistic_row(location[i], category, N_classes, cuts.values,
                                                                   true, d1, d2);
                        location_derivative[i] = d1 - d2;
                        if (cuts.var_leaf != nullptr) {
                              if (category != N_classes) cuts.var_leaf->partials_[category - 1] += d2;
                              if (category != 1) cuts.var_leaf->partials_[category - 2] -= d1;
                        }
                  }
                  if (beta.var_leaf != nullptr) {
                        vector_d_map(beta.var_leaf->partials_, beta.K).noalias()
                            += x_rows.transpose() * vector_d_cmap(location_derivative, n);
                  }
                  if (x.var_leaf != nullptr) x.add_partials(b, n, location_derivative, beta.values);

            }
            //// (Stan's checks when the linear predictor is not finite: the weights, then x)
            if (!std::isfinite(location_sum)) {
                  stan::math::check_finite(function, "Weight vector", beta_values);
                  nico_density_glm_check_x(function, x, pieces);
            }
            return nico_density_scalar_node(total, leaves);

      }

};

////
//// ---- The hooks' bodies ----------------------------------------------------------------------------------
////
template <typename K, int P, typename... Ts>
template <typename... X>
auto hook<tag_density<K, P>, Ts...>::apply(const X&... x) {

      return K::template call<P == 1>(x...);

}

}  // namespace chunked_var
}  // namespace nico
