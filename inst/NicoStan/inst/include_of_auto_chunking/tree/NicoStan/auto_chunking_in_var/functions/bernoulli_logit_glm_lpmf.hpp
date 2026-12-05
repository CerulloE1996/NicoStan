#pragma once
//// bernoulli_logit_glm_lpmf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/bernoulli_logit_glm_lpmf.hpp, term
//// for term and in its order, row by row: ytheta = sign * (x * beta + alpha), the value with Stan's cutoff of 20 and
//// its derivative, written into the store of the evaluation made once instead of the containers Stan makes. x is
//// data, read in place (x(i, j) = x.data()[i + j * rows]), never stored. The forward runs the value and each row's
//// partials chunk by chunk; the weights (no more than min(50, chunk_size)) keep their partials summed over the rows,
//// as a scalar's, in the store of the evaluation; the one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/small_operands_of_a_glm.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> bernoulli_logit_glm_lpmf_by_chunks(const T_y& y,
                                                                             const T_x& x,
                                                                             const T_alpha& alpha,
                                                                             const T_beta& beta) {

      static constexpr const char* function = "bernoulli_logit_glm_lpmf";
      const long R = static_cast<long>(x.rows());
      const long K = static_cast<long>(x.cols());
      //// (Stan's checks, in Stan's order)
      stan::math::check_consistent_size(function, "Vector of dependent variables", y, R);
      stan::math::check_consistent_size(function, "Weight vector", beta, K);
      stan::math::check_consistent_size(function, "Vector of intercepts", alpha, R);
      stan::math::check_bounded(function, "Vector of dependent variables", y, 0, 1);
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr long bytes_of_y = stan::is_stan_scalar<T_y>::value ? 0 : static_cast<long>(sizeof(int));
      const long bytes_of_a_row = 8 * K + bytes_of_a_row_of<T_alpha>() + bytes_of_y;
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
      stan::scalar_seq_view<T_y> y_seq(y);
      static constexpr double cutoff = 20.0;
      double logp = 0.0;
      long first_row_not_finite = -1;
      double ytheta_not_finite = 0.0;
      //// (Stan's own Eigen body of bernoulli_logit_glm_lpmf on each chunk, term for term: ytheta = x * beta (Eigen's
      ////  product of the chunk's rows of x, read in place, with the weights), ytheta = signs * (ytheta + alpha),
      ////  exp_m_ytheta = exp(-ytheta), the sum of the value with Stan's cutoff of 20, theta_derivative, its alpha
      ////  partials, and x' theta_derivative added into the weights' sums; ytheta, exp_m_ytheta and theta_derivative
      ////  held in the one workspace of the chunks, taken once and reused for every chunk)
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_vec(beta_values, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> sums_of_beta_vec(sums_of_the_partials_of_beta, K);
      workspace_of_a_chunk w_ytheta, w_theta_derivative, w_exp_m_ytheta;
      constexpr bool y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value;
      const double sign_scalar = y_is_scalar ? (2.0 * static_cast<double>(y_seq[0]) - 1.0) : 0.0;
      for (long s = 0L; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> x_val(x_values + s, n, K,
                                                                                                 Eigen::OuterStride<>(R));
            if (w_ytheta.room < n) {
                  w_ytheta.place = ::nico::auto_chunking::numbers_of_the_evaluation(n);
                  w_ytheta.room = n;
            }
            Eigen::Map<Eigen::Matrix<double, -1, 1>>(w_ytheta.place, n).noalias() = x_val * beta_vec;
            if constexpr (alpha_has_vars || beta_has_vars) {
                  if (w_theta_derivative.room < n) {
                        w_theta_derivative.place = ::nico::auto_chunking::numbers_of_the_evaluation(n);
                        w_theta_derivative.room = n;
                  }
            }
            if (w_exp_m_ytheta.room < n) {
                  w_exp_m_ytheta.place = ::nico::auto_chunking::numbers_of_the_evaluation(n);
                  w_exp_m_ytheta.room = n;
            }
            Eigen::Map<Eigen::Array<double, -1, 1>> ytheta_arr(w_ytheta.place, n);
            if constexpr (y_is_scalar) {
                  ytheta_arr = sign_scalar * (ytheta_arr + alpha_val);
            } else {
                  const auto signs = 2.0 * Eigen::Map<const Eigen::Array<std::decay_t<decltype(*y.data())>, -1, 1>>(y.data() + s, n).template cast<double>() - 1.0;
                  ytheta_arr = signs * (ytheta_arr + alpha_val);
            }
            const double* const ytheta_ptr = w_ytheta.place;
            if (first_row_not_finite < 0L && (ytheta_arr.isFinite().all() == false)) {
                  for (long i = 0L; i < n; i += 1L) {
                        if (std::isfinite(ytheta_ptr[i]) == false) {
                              first_row_not_finite = s + i;
                              ytheta_not_finite = ytheta_ptr[i];
                              break;
                        }
                  }
            }
            Eigen::Map<Eigen::Array<double, -1, 1>> em_arr(w_exp_m_ytheta.place, n);
            em_arr = (-ytheta_arr).exp();
            double* const d_ptr = w_theta_derivative.place;
            double chunk_logp = 0.0;
            if ((ytheta_arr.abs() <= cutoff).all()) {
                  for (long i = 0L; i < n; i += 1L) {
                        chunk_logp -= std::log1p(w_exp_m_ytheta.place[i]);
                  }
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        if constexpr (y_is_scalar) {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(d_ptr, n) = sign_scalar * em_arr / (em_arr + 1.0);
                        } else {
                              const auto signs = 2.0 * Eigen::Map<const Eigen::Array<std::decay_t<decltype(*y.data())>, -1, 1>>(y.data() + s, n).template cast<double>() - 1.0;
                              Eigen::Map<Eigen::Array<double, -1, 1>>(d_ptr, n) = signs * em_arr / (em_arr + 1.0);
                        }
                  }
            } else {
                  for (long i = 0L; i < n; i += 1L) {
                        const double ytheta_i = ytheta_ptr[i];
                        if (ytheta_i > cutoff) {
                              const double em = w_exp_m_ytheta.place[i];
                              chunk_logp -= em;
                              if constexpr (alpha_has_vars || beta_has_vars) d_ptr[i] = -em;
                        } else if (ytheta_i < -cutoff) {
                              chunk_logp += ytheta_i;
                              if constexpr (alpha_has_vars || beta_has_vars) {
                                    double sign_i = sign_scalar;
                                    if constexpr (y_is_scalar == false) {
                                          sign_i = 2.0 * static_cast<double>(y.data()[s + i]) - 1.0;
                                    }
                                    d_ptr[i] = sign_i;
                              }
                        } else {
                              const double em = w_exp_m_ytheta.place[i];
                              chunk_logp -= std::log1p(em);
                              if constexpr (alpha_has_vars || beta_has_vars) {
                                    double sign_i = sign_scalar;
                                    if constexpr (y_is_scalar == false) {
                                          sign_i = 2.0 * static_cast<double>(y.data()[s + i]) - 1.0;
                                    }
                                    d_ptr[i] = sign_i * em / (em + 1.0);
                              }
                        }
                  }
            }
            logp += chunk_logp;
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(alpha_o, s, n, array_of_a_chunk(w_theta_derivative.place, n));
            }
            if constexpr (beta_has_vars) {
                  sums_of_beta_vec.noalias()
                      += x_val.transpose() * Eigen::Map<const Eigen::Matrix<double, -1, 1>>(w_theta_derivative.place, n);
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  //// (Stan's ytheta = signs * ((x * beta) + alpha), signs = 2 * y - 1)
                  double xbeta_i = 0.0;
                  for (long k = 0; k < K; k++) xbeta_i += x_values[i + k * R] * beta_values[k];
                  const double sign_i = 2 * y_seq[i] - 1;
                  const double ytheta_i = sign_i * (xbeta_i + alpha_o.value(i));
                  if (first_row_not_finite < 0 && !std::isfinite(ytheta_i)) {
                        first_row_not_finite = i;
                        ytheta_not_finite = ytheta_i;
                  }
                  //// (Stan's value: ytheta > cutoff ? -exp(-ytheta) : ytheta < -cutoff ? ytheta : -log1p(exp(-ytheta)))
                  const double exp_m_ytheta_i = std::exp(-ytheta_i);
                  if (ytheta_i > cutoff) {
                        logp += -exp_m_ytheta_i;
                  } else if (ytheta_i < -cutoff) {
                        logp += ytheta_i;
                  } else {
                        logp += -std::log1p(exp_m_ytheta_i);
                  }
                  //// (Stan's theta_derivative: ytheta > cutoff ? -exp(-ytheta) : ytheta < -cutoff ? sign
                  ////  : sign * exp(-ytheta) / (exp(-ytheta) + 1); d/dalpha = it, d/dbeta = x' * it)
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        const double d_i = (ytheta_i > cutoff)
                                               ? -exp_m_ytheta_i
                                               : ((ytheta_i < -cutoff) ? sign_i
                                                                       : sign_i * exp_m_ytheta_i / (exp_m_ytheta_i + 1));
                        if constexpr (alpha_has_vars) {
                              alpha_o.take_the_partial(i, d_i);
                        }
                        if constexpr (beta_has_vars) {
                              for (long k = 0; k < K; k++) sums_of_the_partials_of_beta[k] += x_values[i + k * R] * d_i;
                        }
                  }
            }
      }
      if (!std::isfinite(logp)) {
            //// (Stan's checks of the weights, the intercept and ytheta, the row that is not finite)
            stan::math::check_finite(function, "Weight vector", beta);
            if (alpha_o.is_a_column) {
                  for (long i = 0; i < R; i++) stan::math::check_finite(function, "Intercept", alpha_o.value(i));
            } else {
                  stan::math::check_finite(function, "Intercept", alpha_o.number);
            }
            if (first_row_not_finite >= 0) {
                  stan::math::check_finite(function, "Matrix of independent variables", ytheta_not_finite);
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
