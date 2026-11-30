#pragma once
//// binomial_logit_glm_lpmf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/binomial_logit_glm_lpmf.hpp, term
//// for term and in its order, chunk by chunk: theta = (x * beta).array() + alpha, Eigen's own product of the chunk's
//// rows of x and beta written straight into the chunk's piece of the one workspace (noalias, so no temporary), then
//// alpha added in place; the value n * log_inv_logit(theta) + (N - n) * log1m_inv_logit(theta) with Stan's own scalar
//// log_inv_logit and log1m_inv_logit on each element, as apply_scalar_unary runs them; Stan's
//// binomial_coefficient_log(N, n) unless propto; and theta_derivative = n - N * exp(log_inv_logit(theta)), held in the
//// workspace, its alpha partials written into the store of the evaluation and its beta partials x' * theta_derivative,
//// Eigen's own product of the chunk's rows, added up over the chunks. x is data, read in place (x(i, j) = x.data()[i + j
//// * rows]), never stored. The weights (no more than min(50, chunk_size)) keep their partials summed over the rows, as
//// a scalar's, in the store of the evaluation; the one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/small_operands_of_a_glm.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/log_inv_logit.hpp>
#include <stan/math/prim/fun/log1m_inv_logit.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_N, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> binomial_logit_glm_lpmf_by_chunks(const T_n& n,
                                                                            const T_N& N,
                                                                            const T_x& x,
                                                                            const T_alpha& alpha,
                                                                            const T_beta& beta) {

      static const char* function = "binomial_logit_glm_lpmf";
      //// (Stan's checks, in Stan's order)
      if (stan::math::size_zero(n, N, alpha, beta, x)) {
            return 0;
      }
      const long R = static_cast<long>(stan::math::max_size(n, N, x.col(0), alpha));
      const long K = static_cast<long>(x.cols());
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N);
      stan::math::check_consistent_size(function, "Successes variable", n, R);
      stan::math::check_consistent_size(function, "Population size parameter", N, R);
      stan::math::check_consistent_size(function, "Weight vector", beta, K);
      stan::math::check_consistent_size(function, "Vector of intercepts", alpha, R);
      stan::math::check_size_match(function, "Rows of the matrix of independent variables", x.rows(),
                                   "Number of instances", R);
      stan::math::check_bounded(function, "Successes variable", n, 0, N);
      stan::math::check_nonnegative(function, "Population size parameter", N);
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr bool n_and_N_are_scalars = stan::is_stan_scalar<T_n>::value && stan::is_stan_scalar<T_N>::value;
      constexpr bool coefficient_summand = stan::math::include_summand<propto, T_n, T_N>::value;
      constexpr long bytes_of_n = stan::is_stan_scalar<T_n>::value ? 0 : static_cast<long>(sizeof(int));
      constexpr long bytes_of_N = stan::is_stan_scalar<T_N>::value ? 0 : static_cast<long>(sizeof(int));
      const long bytes_of_a_row = 8 * K + bytes_of_a_row_of<T_alpha>() + bytes_of_n + bytes_of_N;
      //// (cut MW1: rows of x, K numbers each, so the calculator's bytes of one chunk over the bytes of one row; a chunk
      ////  list given for R keeps its own boundaries in the calculator itself)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: alpha, a scalar or a column of the rows)
      operand_run_by_chunks first[1] = {operand_of(alpha, R)};
      operand_run_by_chunks& alpha_o = first[0];
      //// (the weights, K of them: their values and the sums of their rows' partials, in the store of the evaluation)
      double* const beta_values = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const sums_of_the_partials_of_beta = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      if constexpr (stan::is_stan_scalar<T_beta>::value) {
            beta_values[0] = number_of(beta);
      } else {
            const auto* const b = beta.data();
            for (long k = 0; k < K; k++) beta_values[k] = number_of(b[k]);
      }
      for (long k = 0; k < K; k++) sums_of_the_partials_of_beta[k] = 0.0;
      const double* const x_values = x.data();
      stan::scalar_seq_view<T_n> n_seq(n);
      stan::scalar_seq_view<T_N> N_seq(N);
      //// (the counts of a chunk, as Stan's as_value_column_array_or_scalar reads them: a scalar count its number, a
      ////  column of counts an Eigen array of the chunk's counts, mapped where they are; and the counts as numbers)
      const auto counts_of_the_chunk = [](const auto& v, const long s, const long rows) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_integral<V>::value) {
                  (void)s;
                  (void)rows;
                  return static_cast<int>(v);
            } else {
                  return Eigen::Map<const Eigen::Array<int, -1, 1>>(v.data() + s, rows);
            }
      };
      const auto doubles_of = [](const auto& e) {
            if constexpr (std::is_integral<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>(e);
            } else {
                  return e.template cast<double>();
            }
      };
      //// (Stan's log_inv_logit, log1m_inv_logit and binomial_coefficient_log on each element, as apply_scalar_unary
      ////  and apply_scalar_binary run them)
      const auto log_inv_logit_of = [](const auto& e) {
            return e.unaryExpr([](const double u) { return stan::math::log_inv_logit(u); });
      };
      const auto log1m_inv_logit_of = [](const auto& e) {
            return e.unaryExpr([](const double u) { return stan::math::log1m_inv_logit(u); });
      };
      const auto binomial_coefficient_log_of = [](const auto& a, const auto& b) {
            using A = std::decay_t<decltype(a)>;
            using B = std::decay_t<decltype(b)>;
            if constexpr (std::is_integral<A>::value && std::is_integral<B>::value) {
                  return static_cast<double>(stan::math::binomial_coefficient_log(a, b));
            } else if constexpr (std::is_integral<A>::value) {
                  const int a_number = a;
                  return b.unaryExpr(
                      [a_number](const int z) { return static_cast<double>(stan::math::binomial_coefficient_log(a_number, z)); });
            } else if constexpr (std::is_integral<B>::value) {
                  const int b_number = b;
                  return a.unaryExpr(
                      [b_number](const int z) { return static_cast<double>(stan::math::binomial_coefficient_log(z, b_number)); });
            } else {
                  return a.binaryExpr(b, [](const int y, const int z) {
                        return static_cast<double>(stan::math::binomial_coefficient_log(y, z));
                  });
            }
      };
      const auto sum_of_numbers_or_of_the_chunk = [](const auto& e, const long rows) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>(e) * static_cast<double>(rows);
            } else {
                  return static_cast<double>(e.sum());
            }
      };
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_vector(beta_values, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> sums_of_beta(sums_of_the_partials_of_beta, K);
      double logp = 0.0;
      double sum_of_the_coefficients = 0.0;
      workspace_of_a_chunk w_theta, w_log_inv_logit_theta, w_theta_derivative;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long rows = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, rows);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, rows);
            const auto n_c = counts_of_the_chunk(n, s, rows);
            const auto N_c = counts_of_the_chunk(N, s, rows);
            //// (the chunk's rows of x, read in place: rows s to s + rows of each of the K columns, R apart)
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> x_of_the_chunk(
                x_values + s, rows, K, Eigen::OuterStride<>(R));
            //// (Stan's theta = (x * beta).array() + alpha: the product into the chunk's piece of the workspace, taken
            ////  once for the evaluation at the first chunk as workspace_of_a_chunk::hold takes it, then alpha added)
            if (w_theta.room < rows) {
                  w_theta.place = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
                  w_theta.room = rows;
            }
            Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_in_the_workspace(w_theta.place, rows);
            theta_in_the_workspace.noalias() = x_of_the_chunk * beta_vector;
            theta_in_the_workspace.array() += alpha_val;
            const array_of_a_chunk theta(w_theta.place, rows);
            //// (Stan's value: n * log_inv_logit(theta) + (N - n) * log1m_inv_logit(theta))
            const auto log_inv_logit_theta = w_log_inv_logit_theta.hold(log_inv_logit_of(theta), rows);
            //// (cut SQ1e: stock's sum (:115-116) is int n, N with doubles, no packets, one sequential redux through every
            ////  chunk: each term in turn into logp, that sum's own total here)
            // logp += (doubles_of(n_c) * log_inv_logit_theta + doubles_of(N_c - n_c) * log1m_inv_logit_of(theta)).sum();
            const auto the_logp_terms = doubles_of(n_c) * log_inv_logit_theta + doubles_of(N_c - n_c) * log1m_inv_logit_of(theta);
            for (long i = 0; i < rows; i++) logp += the_logp_terms.coeff(i);
            if constexpr (coefficient_summand && !n_and_N_are_scalars) {
                  sum_of_the_coefficients += sum_of_numbers_or_of_the_chunk(binomial_coefficient_log_of(N_c, n_c), rows);
            }
            //// (Stan's theta_derivative = n - N * exp(log_inv_logit(theta)); d/dalpha = it, d/dbeta = x' * it. cut SQ1e:
            ////  int n, N with doubles run coefficient by coefficient in stock (:132-133), so std::exp on each element)
            if constexpr (alpha_has_vars || beta_has_vars) {
                  // const auto theta_derivative
                  //     = w_theta_derivative.hold(doubles_of(n_c) - doubles_of(N_c) * exp_of(log_inv_logit_theta), rows);
                  const auto theta_derivative = w_theta_derivative.hold(
                      doubles_of(n_c) - doubles_of(N_c) * log_inv_logit_theta.unaryExpr([](const double v) { return std::exp(v); }), rows);
                  if constexpr (alpha_has_vars) {
                        take_the_partials_of_the_chunk(alpha_o, s, rows, theta_derivative);
                  }
                  if constexpr (beta_has_vars) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> theta_derivative_vector(
                            theta_derivative.data(), rows);
                        sums_of_beta.noalias() += x_of_the_chunk.transpose() * theta_derivative_vector;
                  }
            }
      }
      //// (the loop of one row at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long rows = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(alpha_o, alpha, s, rows);
      //       for (long i = s; i < s + rows; i++) {
      //             //// (Stan's theta = (x * beta) + alpha)
      //             double xbeta_i = 0.0;
      //             for (long k = 0; k < K; k++) xbeta_i += x_values[i + k * R] * beta_values[k];
      //             const double theta_i = xbeta_i + alpha_o.value(i);
      //             const int n_i = n_seq[i];
      //             const int N_i = N_seq[i];
      //             //// (Stan's value: n * log_inv_logit(theta) + (N - n) * log1m_inv_logit(theta))
      //             const double log_inv_logit_theta_i = stan::math::log_inv_logit(theta_i);
      //             logp += n_i * log_inv_logit_theta_i + (N_i - n_i) * stan::math::log1m_inv_logit(theta_i);
      //             if constexpr (coefficient_summand && !n_and_N_are_scalars) {
      //                   sum_of_the_coefficients += stan::math::binomial_coefficient_log(N_i, n_i);
      //             }
      //             //// (Stan's theta_derivative = n - N * exp(log_inv_logit(theta)); d/dalpha = it, d/dbeta = x' * it)
      //             if constexpr (alpha_has_vars || beta_has_vars) {
      //                   const double d_i = n_i - N_i * std::exp(log_inv_logit_theta_i);
      //                   if constexpr (alpha_has_vars) {
      //                         alpha_o.take_the_partial(i, d_i);
      //                   }
      //                   if constexpr (beta_has_vars) {
      //                         for (long k = 0; k < K; k++) sums_of_the_partials_of_beta[k] += x_values[i + k * R] * d_i;
      //                   }
      //             }
      //       }
      // }
      if (!std::isfinite(logp)) {
            //// (Stan's checks of the weights, the intercept and x)
            stan::math::check_finite(function, "Weight vector", beta);
            if (alpha_o.is_a_column) {
                  for (long i = 0; i < R; i++) stan::math::check_finite(function, "Intercept", alpha_o.value(i));
            } else {
                  stan::math::check_finite(function, "Intercept", alpha_o.number);
            }
            stan::math::check_finite(function, "Matrix of independent variables", x);
      }
      //// (Stan's sum(binomial_coefficient_log(N, n)) * broadcast_n: one value times the rows when n and N are both
      ////  scalars, the sum over the rows otherwise)
      if constexpr (coefficient_summand) {
            if constexpr (n_and_N_are_scalars) {
                  logp += stan::math::binomial_coefficient_log(N_seq[0], n_seq[0]) * R;
            } else {
                  logp += sum_of_the_coefficients;
            }
      }
      if constexpr (beta_has_vars) {
            const auto node_of_beta = [&](const long k) -> stan::math::vari* {
                  if constexpr (stan::is_stan_scalar<T_beta>::value) {
                        return beta.vi_;
                  } else {
                        return beta.data()[k].vi_;
                  }
            };
            return the_node_with_its_small_operands(
                logp, first, 1, K,
                [&](const long k) { return a_var_with_the_sum_of_its_partials(node_of_beta(k),
                                                                              sums_of_the_partials_of_beta[k]); },
                R, rows_of_a_chunk);
      } else {
            return the_node_with_its_small_operands(
                logp, first, 1, 0, [&](const long) { return operand_run_by_chunks(); }, R, rows_of_a_chunk);
      }

}

}  // namespace chunked_functions
}  // namespace nico
