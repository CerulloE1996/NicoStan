#pragma once
//// neg_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_lpmf.hpp, term for term and in its order
//// (digamma(alpha), log1p(1 / beta), log1p(beta), alpha / beta - alpha / (1 + beta); binomial_coefficient_log(n + alpha
//// - 1, alpha - 1) when n is not 0, -(alpha log1p(1 / beta) + n log1p(beta)); the partials of alpha and beta), written
//// into the store of the evaluation made once instead of the VectorBuilders Stan makes. The counts n are read in place
//// as data. The forward runs the value and each row's partials chunk by chunk (the calculator's chunk length); the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_lpmf_by_chunks(const T_n& n,
                                                                      const T_shape& alpha,
                                                                      const T_inv_scale& beta) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, alpha, beta));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_inv_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as poisson_log_lpmf.hpp :26-36)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_inv_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_shape>() + number_column_copied_under_kind_3<T_inv_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (the counts, read in place; operands 0, 1: alpha, beta)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      double logp = 0.0;
      bool every_row_checks = true;
      //// (Stan's VectorBuilders digamma_alpha, log1p_inv_beta, log1p_beta and lambda_m_alpha_over_1p_beta are as long
      ////  as their operands: a scalar operand's terms are worked out once, here, before the chunks, as stock does)
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr bool beta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value;
      const double digamma_alpha_of_a_scalar
          = (alpha_is_a_scalar && alpha_has_vars) ? stan::math::digamma(alpha_o.number) : 0.0;
      //// (cut LP1 d: std::log1p, Stan's log1p's value for x >= -1, its check left to stock's own check of beta; before,
      ////  stan::math::log1p, kept)
      // const double log1p_inv_beta_of_a_scalar
      //     = beta_is_a_scalar ? stan::math::log1p(stan::math::inv(beta_o.number)) : 0.0;
      // const double log1p_beta_of_a_scalar = beta_is_a_scalar ? stan::math::log1p(beta_o.number) : 0.0;
      const double log1p_inv_beta_of_a_scalar = beta_is_a_scalar ? std::log1p(stan::math::inv(beta_o.number)) : 0.0;
      const double log1p_beta_of_a_scalar = beta_is_a_scalar ? std::log1p(beta_o.number) : 0.0;
      const double lambda_of_two_scalars
          = (alpha_is_a_scalar && beta_is_a_scalar)
                ? alpha_o.number / beta_o.number - alpha_o.number / (1 + beta_o.number)
                : 0.0;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(alpha_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& the_column = alpha_has_vars ? alpha_o : beta_o;
            if (the_column.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &the_column;
                  the_column.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            fill_the_rows_of(beta_o, beta, s, c);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  //// (Stan's checks: n nonnegative, alpha and beta positive finite)
                  every_row_checks = every_row_checks && n_i >= 0 && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(beta_dbl) && beta_dbl > 0;
                  //// (cut LP1 d b: a row that fails Stan's checks takes no maths, so binomial_coefficient_log's own checks
                  ////  never throw before Stan's checks throw Stan's message)
                  if (!every_row_checks) continue;
                  double log1p_inv_beta = log1p_inv_beta_of_a_scalar;
                  double log1p_beta = log1p_beta_of_a_scalar;
                  if constexpr (!beta_is_a_scalar) {
                        //// (cut LP1 d: std::log1p, as above; before, stan::math::log1p, kept)
                        // log1p_inv_beta = stan::math::log1p(stan::math::inv(beta_dbl));
                        // log1p_beta = stan::math::log1p(beta_dbl);
                        log1p_inv_beta = std::log1p(stan::math::inv(beta_dbl));
                        log1p_beta = std::log1p(beta_dbl);
                  }
                  if constexpr (include_summand<propto, T_shape>::value) {
                        if (n_i != 0) {
                              logp += stan::math::binomial_coefficient_log(n_i + alpha_dbl - 1.0, alpha_dbl - 1.0);
                        }
                  }
                  logp -= alpha_dbl * log1p_inv_beta + n_i * log1p_beta;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (alpha_takes_it_here) {
                        const double digamma_alpha
                            = alpha_is_a_scalar ? digamma_alpha_of_a_scalar : stan::math::digamma(alpha_dbl);
                        alpha_o.take_the_partial(i, stan::math::digamma(alpha_dbl + n_i) - digamma_alpha
                                                        - log1p_inv_beta);
                  }
                  if (beta_takes_it_here) {
                        const double lambda_m_alpha_over_1p_beta
                            = (alpha_is_a_scalar && beta_is_a_scalar)
                                  ? lambda_of_two_scalars
                                  : alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl);
                        beta_o.take_the_partial(i, lambda_m_alpha_over_1p_beta - n_i / (beta_dbl + 1.0));
                  }
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &alpha_o) {
                              const double digamma_alpha = alpha_is_a_scalar ? digamma_alpha_of_a_scalar : stan::math::digamma(alpha_dbl);
                              partial_of_the_row = stan::math::digamma(alpha_dbl + n_i) - digamma_alpha - log1p_inv_beta;
                        } else {
                              const double lambda_m_alpha_over_1p_beta = (alpha_is_a_scalar && beta_is_a_scalar)
                                                                             ? lambda_of_two_scalars
                                                                             : alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl);
                              partial_of_the_row = lambda_m_alpha_over_1p_beta - n_i / (beta_dbl + 1.0);
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of neg_binomial_lpmf, as the element loop above takes them (prim/prob/neg_binomial_lpmf.hpp
            ////  :110-116): digamma(alpha + n) - digamma(alpha) - log1p(1 / beta) for alpha, alpha / beta - alpha / (1 +
            ////  beta) - n / (beta + 1) for beta; the counts read where they are, one pointer and one number held, as
            ////  poisson_log_lpmf.hpp :166-200; the operands' values from their own records)
            constexpr bool n_is_a_column = !stan::is_stan_scalar<std::decay_t<T_n>>::value;
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_column) {
                        return n.data();
                  } else {
                        return nullptr;
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_column) {
                        return 0;
                  } else {
                        return static_cast<int>(n);
                  }
            }();
            const auto lines = [n_data, n_one](const operand_run_by_chunks* operands,
                                               const long s,
                                               const long m,
                                               double* const* rooms) {

                  const operand_run_by_chunks& alpha_r = operands[0];
                  const operand_run_by_chunks& beta_r = operands[1];
                  double* const alpha_room = rooms[0];
                  double* const beta_room = rooms[1];
                  //// (cut EX4: a scalar alpha's digamma and a scalar beta's log1p(inv(beta)) once, as stock's
                  ////  digamma_alpha and log1p_inv_beta, sized to their operand, prim/prob/neg_binomial_lpmf.hpp :69-82)
                  const double digamma_alpha_of_a_scalar
                      = (alpha_room != nullptr && !alpha_r.is_a_column) ? stan::math::digamma(alpha_r.value(s)) : 0.0;
                  const double log1p_inv_beta_of_a_scalar
                      = (alpha_room != nullptr && !beta_r.is_a_column) ? stan::math::log1p(stan::math::inv(beta_r.value(s))) : 0.0;
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double alpha_dbl = alpha_r.value(i);
                        const double beta_dbl = beta_r.value(i);
                        if (alpha_room != nullptr) {
                              // alpha_room[i - s] = stan::math::digamma(alpha_dbl + n_i) - stan::math::digamma(alpha_dbl)
                              //                     - stan::math::log1p(stan::math::inv(beta_dbl));
                              alpha_room[i - s] = stan::math::digamma(alpha_dbl + n_i)
                                                  - (alpha_r.is_a_column ? stan::math::digamma(alpha_dbl) : digamma_alpha_of_a_scalar)
                                                  - (beta_r.is_a_column ? stan::math::log1p(stan::math::inv(beta_dbl)) : log1p_inv_beta_of_a_scalar);
                        }
                        if (beta_room != nullptr) {
                              beta_room[i - s] = alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl) - n_i / (beta_dbl + 1.0);
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
