#pragma once
//// inv_gamma_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/inv_gamma_lpdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_gamma_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> inv_gamma_lpdf_by_chunks(const T_y& y,
                                                                    const T_shape& alpha,
                                                                    const T_scale& beta) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::lgamma;
      static constexpr const char* function = "inv_gamma_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes, the calculator's measure of a thread's cache share; past it, worked out again by the reverse
      ////  chunk by chunk from Stan's own partial lines below (kind 3), so they never leave the chunk)
      //// (kind 3 only when it saves a store: under kind 3 a column of numbers is copied into the store of the
      ////  evaluation for the reverse (operand_of), so its columns of vars must outnumber its columns of numbers)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / max_size(...))
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool alpha_beta_summand = include_summand<propto, T_shape, T_scale>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
      constexpr bool y_beta_summand = include_summand<propto, T_y, T_scale>::value;
      double sum_lgamma_alpha = 0.0;
      double sum_alpha_log_beta = 0.0;
      double sum_alpha_plus_one_log_y = 0.0;
      double sum_beta_inv_y = 0.0;
      bool every_row_checks = true;
      bool a_y_is_not_positive = false;
      //// (Stan's own Eigen body of inv_gamma_lpdf on each chunk, term for term: log_y = log(y), the sums of
      ////  lgamma(alpha), alpha log_beta, (alpha + 1) log_y and beta inv_y, and the partials log_beta - digamma(alpha) -
      ////  log_y, (beta inv_y - alpha - 1) inv_y, alpha / beta - inv_y; its to_ref intermediates held in the one
      ////  workspace of the chunks, taken once and reused for every chunk. Stan's lgamma and digamma are its scalar
      ////  functions on each element, as apply_scalar_unary runs them. A chunk that fails Stan's checks takes no maths,
      ////  as Stan's checks throw first)
      const auto lgamma_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::lgamma(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::lgamma(x); });
            }
      };
      const auto digamma_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::digamma(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::digamma(x); });
            }
      };
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_log_beta, w_inv_y;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y not NaN; alpha, beta positive finite; then any y <= 0 gives LOG_ZERO)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            if (!every_row_checks) break;
            a_y_is_not_positive = a_y_is_not_positive || any_one_of(y_val <= 0.0);
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            if constexpr (alpha_summand) {
                  //// (cut SQ1: stock's sum(lgamma(alpha)) has no packets, one sequential redux through every chunk; before,
                  ////  sum_of_the_chunk, kept)
                  // if (alpha_o.is_a_column) sum_lgamma_alpha += sum_of_the_chunk(lgamma_of(alpha_val), n);
                  if (alpha_o.is_a_column) add_the_sum_of_the_chunk(sum_lgamma_alpha, lgamma_of(alpha_val), n);
            }
            if constexpr (alpha_beta_summand) {
                  const auto log_beta = w_log_beta.hold(log_of(beta_val), n);
                  if (alpha_o.is_a_column || beta_o.is_a_column) {
                        sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, n);
                  }
                  if constexpr (alpha_has_vars) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, log_beta - digamma_of(alpha_val) - log_y);
                  }
            }
            if constexpr (y_alpha_summand) {
                  if (y_o.is_a_column || alpha_o.is_a_column) {
                        sum_alpha_plus_one_log_y += sum_of_the_chunk((alpha_val + 1.0) * log_y, n);
                  }
            }
            if constexpr (y_beta_summand) {
                  const auto inv_y = w_inv_y.hold(1.0 / y_val, n);
                  if (y_o.is_a_column || beta_o.is_a_column) sum_beta_inv_y += sum_of_the_chunk(beta_val * inv_y, n);
                  if constexpr (y_has_vars) {
                        //// (cut IL1g: stock's int 1, so a one-number y's sum has stock's flags)
                        take_the_partials_of_the_chunk(y_o, s, n, (beta_val * inv_y - alpha_val - 1) * inv_y);
                  }
                  if constexpr (beta_has_vars) {
                        take_the_partials_of_the_chunk(beta_o, s, n, alpha_val / beta_val - inv_y);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y not NaN; alpha, beta positive finite; then any y <= 0 gives LOG_ZERO)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(alpha_i) && alpha_i > 0
                      && std::isfinite(beta_i) && beta_i > 0;
                  a_y_is_not_positive = a_y_is_not_positive || y_i <= 0;
                  const double log_y_i = std::log(y_i);
                  if constexpr (alpha_summand) {
                        if (alpha_o.is_a_column) sum_lgamma_alpha += lgamma(alpha_i);
                  }
                  //// (Stan's partials: with the alpha, beta summand d/dalpha = log_beta - digamma(alpha) - log_y;
                  ////  with the y, beta summand d/dy = (beta * inv_y - alpha - 1) * inv_y, d/dbeta = alpha / beta - inv_y)
                  if constexpr (alpha_beta_summand) {
                        const double log_beta_i = std::log(beta_i);
                        if (alpha_o.is_a_column || beta_o.is_a_column) sum_alpha_log_beta += alpha_i * log_beta_i;
                        if constexpr (alpha_has_vars) {
                              alpha_o.take_the_partial(i, log_beta_i - digamma(alpha_i) - log_y_i);
                        }
                  }
                  if constexpr (y_alpha_summand) {
                        if (y_o.is_a_column || alpha_o.is_a_column) sum_alpha_plus_one_log_y += (alpha_i + 1.0) * log_y_i;
                  }
                  if constexpr (y_beta_summand) {
                        const double inv_y_i = inv(y_i);
                        if (y_o.is_a_column || beta_o.is_a_column) sum_beta_inv_y += beta_i * inv_y_i;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, (beta_i * inv_y_i - alpha_i - 1) * inv_y_i);
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i, alpha_i / beta_i - inv_y_i);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(beta));
      }
      //// (Stan's own order: no summand kept gives 0 before the test of y <= 0; inv_gamma_lpdf.hpp:
      ////  if (!include_summand<propto, T_y, T_shape, T_scale>::value) return 0)
      if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
            return 0.0;
      }
      if (a_y_is_not_positive) {
            return stan::math::var(stan::math::LOG_ZERO);
      }
      const double N = static_cast<double>(R);
      if constexpr (alpha_summand) {
            if (!alpha_o.is_a_column) sum_lgamma_alpha = lgamma(alpha_o.number) * N;
      }
      if constexpr (alpha_beta_summand) {
            if (!alpha_o.is_a_column && !beta_o.is_a_column) {
                  sum_alpha_log_beta = alpha_o.number * std::log(beta_o.number) * N;
            }
      }
      if constexpr (y_alpha_summand) {
            if (!y_o.is_a_column && !alpha_o.is_a_column) {
                  sum_alpha_plus_one_log_y = (alpha_o.number + 1.0) * std::log(y_o.number) * N;
            }
      }
      if constexpr (y_beta_summand) {
            if (!y_o.is_a_column && !beta_o.is_a_column) {
                  sum_beta_inv_y = beta_o.number * inv(y_o.number) * N;
            }
      }
      double logp = 0.0;
      //// (cut SN1ig: stock's sum(...) * N / size or max_size of the term's own operands (:85, :90, :96, :102), left to
      ////  right, when a column is in the term; a term of one-number operands is already its value times N, stock's
      ////  * N / 1. The four lines before, kept)
      // if constexpr (alpha_summand) logp -= sum_lgamma_alpha;
      // if constexpr (alpha_beta_summand) logp += sum_alpha_log_beta;
      // if constexpr (y_alpha_summand) logp -= sum_alpha_plus_one_log_y;
      // if constexpr (y_beta_summand) logp -= sum_beta_inv_y;
      if constexpr (alpha_summand) {
            logp -= alpha_o.is_a_column ? sum_lgamma_alpha * N / static_cast<double>(stan::math::size(alpha)) : sum_lgamma_alpha;
      }
      if constexpr (alpha_beta_summand) {
            logp += (alpha_o.is_a_column || beta_o.is_a_column)
                        ? sum_alpha_log_beta * N / static_cast<double>(stan::math::max_size(alpha, beta))
                        : sum_alpha_log_beta;
      }
      if constexpr (y_alpha_summand) {
            logp -= (y_o.is_a_column || alpha_o.is_a_column)
                        ? sum_alpha_plus_one_log_y * N / static_cast<double>(stan::math::max_size(y, alpha))
                        : sum_alpha_plus_one_log_y;
      }
      if constexpr (y_beta_summand) {
            logp -= (y_o.is_a_column || beta_o.is_a_column)
                        ? sum_beta_inv_y * N / static_cast<double>(stan::math::max_size(y, beta))
                        : sum_beta_inv_y;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of inv_gamma_lpdf, as the kept element loop above takes them: d/dy = (beta * inv_y -
            ////  alpha - 1) * inv_y, d/dalpha = log_beta - digamma(alpha) - log_y, d/dbeta = alpha / beta - inv_y; the
            ////  operands' values read from their own records in the store, nothing captured)
            const auto partials_of_a_chunk = [](const operand_run_by_chunks* operands,
                                                const int k,
                                                const long s,
                                                const long n,
                                                double* partials) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  if (k == 0) {
                        for (long i = s; i < s + n; i++) {
                              const double inv_y_i = stan::math::inv(y_r.value(i));
                              partials[i - s] = (beta_r.value(i) * inv_y_i - alpha_r.value(i) - 1) * inv_y_i;
                        }
                  } else if (k == 1) {
                        for (long i = s; i < s + n; i++) {
                              const double log_y_i = std::log(y_r.value(i));
                              const double log_beta_i = std::log(beta_r.value(i));
                              partials[i - s] = log_beta_i - stan::math::digamma(alpha_r.value(i)) - log_y_i;
                        }
                  } else {
                        for (long i = s; i < s + n; i++) {
                              const double inv_y_i = stan::math::inv(y_r.value(i));
                              partials[i - s] = alpha_r.value(i) / beta_r.value(i) - inv_y_i;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, decltype(partials_of_a_chunk)>(logp,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
