#pragma once
//// frechet_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/frechet_lccdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/frechet_lccdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> frechet_lccdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_scale& sigma) {

      static constexpr const char* function = "frechet_lccdf";
      //// (Stan reads row n of every operand; consistent sizes, so no row is read past an operand's end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma, alpha));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      //// (Stan's value, the sum of log1m(exp(-pow_n)), pow_n = (sigma / y)^alpha, and partials with rep_deriv = pow_n /
      ////  (1 / exp_n - 1): d/dy = -alpha / y rep_deriv, d/dalpha = -log(y / sigma) rep_deriv, d/dsigma = alpha / sigma
      ////  rep_deriv)
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      //// (stock is a scalar loop over the rows (scalar_seq_view), so the loop of one row at a time is kept; the terms
      ////  of scalar operands only (sigma / y, log(y / sigma), alpha / y, alpha / sigma) are worked out once, here,
      ////  before the chunks, the same numbers each row of stock works out again)
      constexpr bool y_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr bool sigma_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr bool y_and_sigma_are_scalars = y_is_a_scalar && sigma_is_a_scalar;
      constexpr bool alpha_and_y_are_scalars = alpha_is_a_scalar && y_is_a_scalar;
      constexpr bool alpha_and_sigma_are_scalars = alpha_is_a_scalar && sigma_is_a_scalar;
      const double sigma_over_y_of_scalars = y_and_sigma_are_scalars ? sigma_o.number / y_o.number : 0.0;
      const double log_y_over_sigma_of_scalars
          = (y_and_sigma_are_scalars && alpha_has_vars) ? stan::math::log(y_o.number / sigma_o.number) : 0.0;
      const double alpha_over_y_of_scalars = alpha_and_y_are_scalars ? alpha_o.number / y_o.number : 0.0;
      const double alpha_over_sigma_of_scalars = alpha_and_sigma_are_scalars ? alpha_o.number / sigma_o.number : 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  //// (Stan's checks: y positive; alpha, sigma positive finite)
                  every_row_checks = every_row_checks && y_dbl > 0 && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  const double sigma_over_y = y_and_sigma_are_scalars ? sigma_over_y_of_scalars : sigma_dbl / y_dbl;
                  const double pow_n = std::pow(sigma_over_y, alpha_dbl);
                  const double exp_n = stan::math::exp(-pow_n);
                  //// (Stan's log1m(exp_n), its value log1p(-exp_n), not throwing before Stan's checks do)
                  ccdf_log += std::log1p(-exp_n);
                  // ccdf_log += stan::math::log1m(exp_n);
                  const double rep_deriv = pow_n / (1.0 / exp_n - 1);
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (y_takes_it_here) {
                        const double alpha_over_y
                            = alpha_and_y_are_scalars ? alpha_over_y_of_scalars : alpha_dbl / y_dbl;
                        y_o.take_the_partial(i, -(alpha_over_y * rep_deriv));
                  }
                  if (alpha_takes_it_here) {
                        const double log_y_over_sigma = y_and_sigma_are_scalars ? log_y_over_sigma_of_scalars
                                                                                : stan::math::log(y_dbl / sigma_dbl);
                        alpha_o.take_the_partial(i, -(log_y_over_sigma * rep_deriv));
                  }
                  if (sigma_takes_it_here) {
                        const double alpha_over_sigma
                            = alpha_and_sigma_are_scalars ? alpha_over_sigma_of_scalars : alpha_dbl / sigma_dbl;
                        sigma_o.take_the_partial(i, alpha_over_sigma * rep_deriv);
                  }
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &y_o) {
                              const double alpha_over_y = alpha_and_y_are_scalars ? alpha_over_y_of_scalars : alpha_dbl / y_dbl;
                              partial_of_the_row = -(alpha_over_y * rep_deriv);
                        } else if (column_added_in_the_forward == &alpha_o) {
                              const double log_y_over_sigma = y_and_sigma_are_scalars ? log_y_over_sigma_of_scalars : stan::math::log(y_dbl / sigma_dbl);
                              partial_of_the_row = -(log_y_over_sigma * rep_deriv);
                        } else {
                              const double alpha_over_sigma = alpha_and_sigma_are_scalars ? alpha_over_sigma_of_scalars : alpha_dbl / sigma_dbl;
                              partial_of_the_row = alpha_over_sigma * rep_deriv;
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      //// (the loop as it was, every term worked out on each row, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double sigma_dbl = sigma_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double pow_n = std::pow(sigma_dbl / y_dbl, alpha_dbl);
                  const double exp_n = stan::math::exp(-pow_n);
                  ccdf_log += stan::math::log1m(exp_n);
                  const double rep_deriv = pow_n / (1.0 / exp_n - 1);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -(alpha_dbl / y_dbl * rep_deriv));
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, -(stan::math::log(y_dbl / sigma_dbl) * rep_deriv));
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, alpha_dbl / sigma_dbl * rep_deriv);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of frechet_lccdf, as the element loop above takes them (prim/prob/frechet_lccdf.hpp
            ////  :60-73): pow_n = (sigma / y)^alpha, exp_n = exp(-pow_n), rep_deriv = pow_n / (1 / exp_n - 1): -alpha / y
            ////  rep_deriv for y, -log(y / sigma) rep_deriv for alpha, alpha / sigma rep_deriv for sigma; the operands'
            ////  values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  for (long i = s; i < s + m; i++) {
                        const double y_dbl = y_r.value(i);
                        const double sigma_dbl = sigma_r.value(i);
                        const double alpha_dbl = alpha_r.value(i);
                        const double pow_n = std::pow(sigma_dbl / y_dbl, alpha_dbl);
                        const double exp_n = stan::math::exp(-pow_n);
                        const double rep_deriv = pow_n / (1.0 / exp_n - 1);
                        if (y_room != nullptr) y_room[i - s] = -(alpha_dbl / y_dbl * rep_deriv);
                        if (alpha_room != nullptr) alpha_room[i - s] = -(stan::math::log(y_dbl / sigma_dbl) * rep_deriv);
                        if (sigma_room != nullptr) sigma_room[i - s] = alpha_dbl / sigma_dbl * rep_deriv;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
