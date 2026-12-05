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
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_vector(beta_values, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> sums_of_beta(sums_of_the_partials_of_beta, K);
      double logp = 0.0;
      double sum_of_the_coefficients = 0.0;
      //// (Pure-A1 single-pass register-resident chunk fusion: x*beta into w_theta, then one fused loop over 0..rows-1
      ////  computing theta, log_inv_logit, log1m_inv_logit, binomial_coefficient_log, and theta_derivative written in
      ////  place into w_theta; drops w_log_inv_logit_theta and w_theta_derivative, exact Stock sequential order)
      workspace_of_a_chunk w_theta, w_exp_abs;
      constexpr bool n_is_scalar = stan::is_stan_scalar<std::decay_t<T_n>>::value;
      constexpr bool N_is_scalar = stan::is_stan_scalar<std::decay_t<T_N>>::value;
      const int n_scalar = n_is_scalar ? n_seq[0] : 0;
      const int N_scalar = N_is_scalar ? N_seq[0] : 0;
      for (long s = 0L; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> x_of_the_chunk(
                x_values + s, m, K, Eigen::OuterStride<>(R));
            if (w_theta.room < m) {
                  w_theta.place = ::nico::auto_chunking::numbers_of_the_evaluation(m);
                  w_theta.room = m;
            }
            if (w_exp_abs.room < m) {
                  w_exp_abs.place = ::nico::auto_chunking::numbers_of_the_evaluation(m);
                  w_exp_abs.room = m;
            }
            Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_in_the_workspace(w_theta.place, m);
            theta_in_the_workspace.noalias() = x_of_the_chunk * beta_vector;
            Eigen::Map<Eigen::Array<double, -1, 1>> theta_arr(w_theta.place, m);
            theta_arr += alpha_val;
            Eigen::Map<Eigen::Array<double, -1, 1>>(w_exp_abs.place, m) = (-theta_arr.abs()).exp();
            double* const theta_buf = w_theta.place;
            const double* const exp_abs_buf = w_exp_abs.place;
            for (long i = 0L; i < m; i += 1L) {
                  int n_i = n_scalar;
                  if constexpr (n_is_scalar == false) {
                        n_i = n.data()[s + i];
                  }
                  int N_i = N_scalar;
                  if constexpr (N_is_scalar == false) {
                        N_i = N.data()[s + i];
                  }
                  const double theta_i = theta_buf[i];
                  const double e_i = exp_abs_buf[i];
                  const double softplus_m = std::log1p(e_i);
                  double lil_i = 0.0;
                  double l1mil_i = 0.0;
                  double p_i = 0.0;
                  if (theta_i >= 0.0) {
                        lil_i = -softplus_m;
                        l1mil_i = -theta_i - softplus_m;
                        p_i = 1.0 / (1.0 + e_i);
                  } else {
                        lil_i = theta_i - softplus_m;
                        l1mil_i = -softplus_m;
                        p_i = e_i / (1.0 + e_i);
                  }
                  logp += static_cast<double>(n_i) * lil_i
                          + static_cast<double>(N_i - n_i) * l1mil_i;
                  if constexpr (coefficient_summand && (n_and_N_are_scalars == false)) {
                        sum_of_the_coefficients += stan::math::binomial_coefficient_log(N_i, n_i);
                  }
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        theta_buf[i] = static_cast<double>(n_i) - static_cast<double>(N_i) * p_i;
                  }
            }
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(alpha_o, s, m, array_of_a_chunk(w_theta.place, m));
            }
            if constexpr (beta_has_vars) {
                  sums_of_beta.noalias()
                      += x_of_the_chunk.transpose() * Eigen::Map<const Eigen::Matrix<double, -1, 1>>(w_theta.place, m);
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
            return the_node_with_its_small_operands(logp, first, 1, K, [&](const long k) {
                  stan::math::vari* node = nullptr;
                  if constexpr (stan::is_stan_scalar<T_beta>::value) {
                        node = beta.vi_;
                  } else {
                        node = beta.data()[k].vi_;
                  }
                  return a_var_with_the_sum_of_its_partials(node, sums_of_the_partials_of_beta[k]);
            }, R, rows_of_a_chunk);
      } else {
            return the_node_with_its_small_operands(
                logp, first, 1, 0, [&](const long) { return operand_run_by_chunks(); }, R, rows_of_a_chunk);
      }

}

}  // namespace chunked_functions
}  // namespace nico
