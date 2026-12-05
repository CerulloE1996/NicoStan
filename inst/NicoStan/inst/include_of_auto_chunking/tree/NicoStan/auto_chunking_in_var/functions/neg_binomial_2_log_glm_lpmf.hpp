#pragma once
//// neg_binomial_2_log_glm_lpmf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_log_glm_lpmf.hpp, term
//// for term (theta = x beta + alpha; log_phi; logsumexp_theta_logphi as Stan selects it; y_plus_phi; the log density
//// -sum(lgamma(y + 1)), sum(multiply_log(phi, phi) - lgamma(phi)), -sum(y_plus_phi logsumexp_theta_logphi),
//// sum(y theta), sum(lgamma(y_plus_phi)); theta_derivative = y - exp(theta) y_plus_phi / (exp(theta) + phi), the
//// partials of alpha theta_derivative, of beta x' theta_derivative, of phi 1 - y_plus_phi / (exp(theta) + phi) +
//// log_phi - logsumexp_theta_logphi + digamma(y_plus_phi) - digamma(phi)), each row's own, Stan's broadcast of a scalar
//// summed row by row. The chunk's theta, then its theta_derivative, are in ONE chunk-sized store taken once before the
//// chunk loop (x.middleRows(s, c) beta into it, Eigen's own product, nothing made); beta's partials are added chunk by
//// chunk (x.middleRows(s, c)' times the chunk's theta_derivative) into beta's store of the evaluation. The counts y
//// and the matrix x are read in place as data. Operands of the helper: alpha and phi (N rows or one number) and beta
//// (K rows): one node of the helper for each length when both lengths hold vars, their values added (as
//// poisson_log_glm_lpmf does), else one node. Nothing bigger than min(50, chunk_size) is made. (This replaces the fixed
//// 32-row block of the header, a fixed chunk constant.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <cmath>
#include <string>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta, typename T_precision>
stan::return_type_t<T_x, T_alpha, T_beta, T_precision> neg_binomial_2_log_glm_lpmf_by_chunks(const T_y& y,
                                                                                            const T_x& x,
                                                                                            const T_alpha& alpha,
                                                                                            const T_beta& beta,
                                                                                            const T_precision& phi) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_2_log_glm_lpmf";
      const long N = static_cast<long>(x.rows());
      const long K = static_cast<long>(x.cols());
      //// (Stan's size checks, in Stan's order)
      stan::math::check_consistent_size(function, "Vector of dependent variables", y, N);
      stan::math::check_consistent_size(function, "Weight vector", beta, K);
      stan::math::check_consistent_size(function, "Vector of precision parameters", phi, N);
      stan::math::check_consistent_size(function, "Vector of intercepts", alpha, N);
      //// (cut MW1nb, as bernoulli_logit_glm_lpmf.hpp's MW1: rows of x, K numbers each, with alpha, phi and y, so the
      ////  calculator's bytes of one chunk over the bytes of one row; before, chunk_size_of(N), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(N);
      constexpr long bytes_of_y = stan::is_stan_scalar<T_y>::value ? 0 : static_cast<long>(sizeof(int));
      const long bytes_of_a_row = 8 * K + bytes_of_a_row_of<T_alpha>() + bytes_of_a_row_of<T_precision>() + bytes_of_y;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row);
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr bool phi_has_vars = !stan::is_constant_all<T_precision>::value;
      //// (the counts, read in place; the operands alpha, phi (N rows) and beta (K rows))
      stan::scalar_seq_view<T_y> y_vec(y);
      operand_run_by_chunks alpha_o = operand_of(alpha, N);
      operand_run_by_chunks phi_o = operand_of(phi, N);
      operand_run_by_chunks beta_o = operand_of(beta, K);
      fill_the_rows_of(beta_o, beta, 0, K);
      //// (beta's numbers in one place for Eigen's product, and its partials from 0, both in the store of the
      ////  evaluation)
      double* const beta_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      bool beta_is_finite = true;
      for (long k = 0; k < K; k++) {
            beta_numbers[k] = beta_o.value(k);
            beta_is_finite = beta_is_finite && std::isfinite(beta_numbers[k]);
      }
      if constexpr (beta_has_vars) {
            for (long k = 0; k < K; k++) beta_o.partials[k] = 0.0;
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_vector(beta_numbers, K);
      //// (the ONE chunk-sized store: the chunk's theta, then its theta_derivative)
      double* const store_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk);
      //// (cut KL1nb: the chunk's theta_exp (stock :242, theta.exp()) and a vector phi's log_phi (stock :194, log(phi_arr)),
      ////  each Eigen's packet function over the chunk, held in a piece of the one workspace of the chunks)
      workspace_of_a_chunk w_theta_exp, w_log_phi;
      double logp = 0.0;
      bool every_row_checks = beta_is_finite;
      long first_row_whose_theta_is_not_finite = -1;
      //// (a phi of one value, as stock reads a phi that is not a vector (prim/prob/neg_binomial_2_log_glm_lpmf.hpp:90,
      ////  :116-118, :178-180): log(phi), N (multiply_log(phi, phi) - lgamma(phi)) and digamma(phi) worked out once, not
      ////  once an element)
      const bool phi_is_one_value = !phi_o.is_a_column;
      const double log_of_one_phi = phi_is_one_value ? std::log(phi_o.value(0)) : 0.0;
      const double digamma_of_one_phi = (phi_has_vars && phi_is_one_value) ? stan::math::digamma(phi_o.value(0)) : 0.0;
      // if constexpr (include_summand<propto, T_precision>::value) {
      //       if (phi_is_one_value) {
      //             const double phi_of_one_value = phi_o.value(0);
      //             logp += static_cast<double>(N) * (stan::math::multiply_log(phi_of_one_value, phi_of_one_value) - stan::math::lgamma(phi_of_one_value));
      //       }
      // }
      //// (cut NB4: stock's value (:160-195) in its own order: logp = 0; logp -= sum(lgamma(y + 1)); a vector phi's
      ////  multiply_log(phi, phi) - lgamma(phi) one element at a time into logp (a phi of one value N (...) once);
      ////  logp -= sum(y_plus_phi logsumexp_theta_logphi), two plain arrays, Eigen's packet sum a chunk at a time;
      ////  logp += sum(y theta) and logp += sum(lgamma(y_plus_phi)), int y with doubles and a lambda, no packets, one
      ////  sequential redux each through every chunk. Each sum its own total; when a vector phi's terms go into logp,
      ////  sum(lgamma(y + 1)) is taken first over every count, so they land on stock's -sum(lgamma(y + 1)))
      constexpr bool y_is_a_vector = stan::is_vector<T_y>::value;
      constexpr bool phi_is_a_vector = stan::is_vector<T_precision>::value;
      constexpr bool the_y_sum_goes_first = include_summand<propto>::value && include_summand<propto, T_precision>::value
                                            && phi_is_a_vector;
      double sum_of_lgamma_of_y_plus_1 = 0.0;
      double sum_of_y_plus_phi_times_logsumexp = 0.0;
      double sum_of_y_theta = 0.0;
      double sum_of_lgamma_of_y_plus_phi = 0.0;
      if constexpr (the_y_sum_goes_first) {
            if constexpr (y_is_a_vector) {
                  for (long i = 0; i < N; i++) sum_of_lgamma_of_y_plus_1 += stan::math::lgamma(static_cast<double>(y_vec[i]) + 1.0);
                  logp -= sum_of_lgamma_of_y_plus_1;
            } else {
                  logp -= stan::math::lgamma(static_cast<double>(y_vec[0]) + 1.0) * static_cast<double>(N);
            }
      }
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long c = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            fill_the_rows_of(phi_o, phi, s, c);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_of_the_chunk(store_of_a_chunk, c);
            //// (Stan's theta = x beta, then += alpha)
            theta_of_the_chunk.noalias() = x.middleRows(s, c) * beta_vector;
            //// (cut KL1nb: stock's theta += alpha (:191) on the chunk, then theta_exp = theta.exp() (:242) and a vector phi's
            ////  log_phi = log(phi_arr) (:194), Eigen's packet exp and log over the chunk)
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, c);
            theta_of_the_chunk.array() += alpha_val;
            const auto phi_val = values_of_the_chunk(phi_o, phi, s, c);
            if (w_theta_exp.room < c) {
                  w_theta_exp.place = ::nico::auto_chunking::numbers_of_the_evaluation(c);
                  w_theta_exp.room = c;
            }
            Eigen::Map<Eigen::Array<double, -1, 1>> exp_abs_arr(w_theta_exp.place, c);
            const double* log_phi_ptr = nullptr;
            if (phi_is_one_value) {
                  exp_abs_arr = (-(theta_of_the_chunk.array() - log_of_one_phi).abs()).exp();
            } else {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(phi_val)>>::value == false) {
                        if (w_log_phi.room < c) {
                              w_log_phi.place = ::nico::auto_chunking::numbers_of_the_evaluation(c);
                              w_log_phi.room = c;
                        }
                        Eigen::Map<Eigen::Array<double, -1, 1>> log_phi_arr(w_log_phi.place, c);
                        log_phi_arr = phi_val.log();
                        log_phi_ptr = w_log_phi.place;
                        exp_abs_arr = (-(theta_of_the_chunk.array() - log_phi_arr).abs()).exp();
                  } else {
                        exp_abs_arr = (-(theta_of_the_chunk.array() - log_of_one_phi).abs()).exp();
                  }
            }
            const double* const exp_abs_buf = w_theta_exp.place;
            for (long k = 0L; k < c; k += 1L) {
                  const long i = s + k;
                  double alpha_i = 0.0;
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                        alpha_i = static_cast<double>(alpha_val);
                  } else {
                        alpha_i = alpha_val[k];
                  }
                  const double y_i = static_cast<double>(y_vec[i]);
                  double phi_i = 0.0;
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(phi_val)>>::value) {
                        phi_i = static_cast<double>(phi_val);
                  } else {
                        phi_i = phi_val[k];
                  }
                  every_row_checks = every_row_checks && std::isfinite(alpha_i) && y_i >= 0 && std::isfinite(phi_i)
                                     && phi_i > 0;
                  const double theta_i = theta_of_the_chunk[k];
                  if ((std::isfinite(theta_i) == false) && first_row_whose_theta_is_not_finite < 0L) {
                        first_row_whose_theta_is_not_finite = i;
                  }
                  const double log_phi = (log_phi_ptr != nullptr) ? log_phi_ptr[k] : log_of_one_phi;
                  const double e_k = exp_abs_buf[k];
                  const double inv_1pe = 1.0 / (1.0 + e_k);
                  double logsumexp_theta_logphi = 0.0;
                  double prob_mu = 0.0;
                  if (theta_i >= log_phi) {
                        logsumexp_theta_logphi = theta_i + std::log1p(e_k);
                        prob_mu = inv_1pe;
                  } else {
                        logsumexp_theta_logphi = log_phi + std::log1p(e_k);
                        prob_mu = e_k * inv_1pe;
                  }
                  const double y_plus_phi = y_i + phi_i;
                  if constexpr (include_summand<propto>::value && y_is_a_vector && (the_y_sum_goes_first == false)) {
                        sum_of_lgamma_of_y_plus_1 += stan::math::lgamma(y_i + 1.0);
                  }
                  if constexpr (include_summand<propto, T_precision>::value && phi_is_a_vector) {
                        logp += stan::math::multiply_log(phi_i, phi_i) - stan::math::lgamma(phi_i);
                  }
                  sum_of_y_plus_phi_times_logsumexp += y_plus_phi * logsumexp_theta_logphi;
                  if constexpr (include_summand<propto, T_x, T_alpha, T_beta>::value) {
                        sum_of_y_theta += y_i * theta_i;
                  }
                  if constexpr (include_summand<propto, T_precision>::value && (y_is_a_vector || phi_is_a_vector)) {
                        sum_of_lgamma_of_y_plus_phi += stan::math::lgamma(y_plus_phi);
                  }
                  const double theta_derivative = y_i - y_plus_phi * prob_mu;
                  theta_of_the_chunk[k] = theta_derivative;
                  if constexpr (phi_has_vars) {
                        const double inv_exp_plus_phi = (theta_i >= log_phi) ? ((e_k * inv_1pe) / phi_i) : (inv_1pe / phi_i);
                        if (phi_is_one_value) {
                              phi_o.take_the_partial(i, -y_plus_phi * inv_exp_plus_phi + log_phi - logsumexp_theta_logphi
                                                            + stan::math::digamma(y_plus_phi) - digamma_of_one_phi);
                        } else {
                              phi_o.take_the_partial(i, 1.0 - y_plus_phi * inv_exp_plus_phi + log_phi - logsumexp_theta_logphi
                                                            + stan::math::digamma(y_plus_phi) - stan::math::digamma(phi_i));
                        }
                  }
            }
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(alpha_o, s, c, array_of_a_chunk(store_of_a_chunk, c));
            }
            if constexpr (beta_has_vars) {
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> partials_of_beta(beta_o.partials, K);
                  partials_of_beta.noalias() += x.middleRows(s, c).transpose() * theta_of_the_chunk;
            }
      }
      //// (cut NB4: the sums into logp in stock's order, :160-195)
      if constexpr (include_summand<propto>::value && !the_y_sum_goes_first) {
            if constexpr (y_is_a_vector) {
                  logp -= sum_of_lgamma_of_y_plus_1;
            } else {
                  logp -= stan::math::lgamma(static_cast<double>(y_vec[0]) + 1.0) * static_cast<double>(N);
            }
      }
      if constexpr (include_summand<propto, T_precision>::value && !phi_is_a_vector) {
            const double phi_of_one_value = phi_o.value(0);
            logp += static_cast<double>(N) * (stan::math::multiply_log(phi_of_one_value, phi_of_one_value) - stan::math::lgamma(phi_of_one_value));
      }
      logp -= sum_of_y_plus_phi_times_logsumexp;
      if constexpr (include_summand<propto, T_x, T_alpha, T_beta>::value) {
            logp += sum_of_y_theta;
      }
      if constexpr (include_summand<propto, T_precision>::value) {
            if constexpr (y_is_a_vector || phi_is_a_vector) {
                  logp += sum_of_lgamma_of_y_plus_phi;
            } else {
                  logp += stan::math::lgamma(static_cast<double>(y_vec[0]) + phi_o.value(0)) * static_cast<double>(N);
            }
      }
      if (!every_row_checks || first_row_whose_theta_is_not_finite >= 0) {
            //// (a row out of bounds: Stan's own checks, in Stan's order, row by row, Stan's own messages)
            stans_check_on_the_rows(function, "Weight vector", beta_o, K, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Intercept", alpha_o, N, stans_check_of_a_row::finite);
            stan::math::check_nonnegative(function, "Failures variables", y);
            stans_check_on_the_rows(function, "Precision parameter", phi_o, N, stans_check_of_a_row::positive_finite);
            const long i = first_row_whose_theta_is_not_finite;
            if (i >= 0) {
                  const std::string name = "Matrix of independent variables["
                                           + std::to_string(i + stan::error_index::value) + "]";
                  stans_check_of_one_row(function, name.c_str(), stans_check_of_a_row::finite,
                                         x.row(i).dot(beta_vector) + alpha_o.value(i));
            }
      }
      //// (cut NB3: a phi of one value, stock's N_instances + sum(...), the N once)
      if constexpr (phi_has_vars) {
            if (phi_is_one_value) phi_o.partial_of_the_scalar = static_cast<double>(N) + phi_o.partial_of_the_scalar;
      }
      //// (the nodes: alpha and phi over the N rows, beta over its K rows)
      const bool a_column_of_N_rows_holds_vars = (alpha_o.has_vars && alpha_o.is_a_column)
                                                 || (phi_o.has_vars && phi_o.is_a_column);
      const operand_run_by_chunks of_the_N_rows[2] = {alpha_o, phi_o};
      if (a_column_of_N_rows_holds_vars && beta_o.has_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, of_the_N_rows, N, rows_of_a_chunk))
                   + stan::math::var(new node_of_a_function_run_by_chunks<1>(
                       0.0, &beta_o, K, ::nico::auto_chunking::chunk_size_of(K)));
      }
      if (a_column_of_N_rows_holds_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, of_the_N_rows, N, rows_of_a_chunk));
      }
      //// (alpha and phi numbers or one var each: they go with beta's node, their scalar sums read once)
      const operand_run_by_chunks all_three[3] = {beta_o, alpha_o, phi_o};
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, all_three, beta_o.has_vars ? K : 0,
                                                                     ::nico::auto_chunking::chunk_size_of(K)));

}

}  // namespace chunked_functions
}  // namespace nico
