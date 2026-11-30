#pragma once
//// uniform_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/uniform_lcdf.hpp, term for term (the sum of log((y - alpha) /
//// (beta - alpha)), y's 1 / (y - alpha), alpha's (y - beta) / ((beta - alpha)(y - alpha)), beta's -1 / (beta -
//// alpha)), one row at a time, written into the store of the evaluation made once instead of the containers Stan
//// makes; Stan's minus infinity when a y lies outside [alpha, beta]. A scalar's partial is the sum of its rows, which
//// is Stan's size(...) factors. The forward runs chunk by chunk, the chunk the calculator's (chunk_size_of); the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_lcdf_by_chunks(const T_y& y,
                                                               const T_low& alpha,
                                                               const T_high& beta) {

      static constexpr const char* function = "uniform_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Lower bound parameter", alpha,
                                         "Upper bound parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_low>() + bytes_of_a_row_of<T_high>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_low>() + bytes_of_a_row_of<T_high>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_low>>::value && !stan::is_constant_all<T_low>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_high>>::value && !stan::is_constant_all<T_high>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_low>()
                                         + number_column_copied_under_kind_3<T_high>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_low>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_high>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      double cdf_log = 0.0;
      bool every_row_checks = true;
      bool a_y_is_outside = false;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing; the rows
      ////  added counted for the take-back at the minus-infinity return, as lognormal_lpdf.hpp's)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      long rows_added_in_the_forward = 0;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : beta_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of uniform_lcdf on each chunk, term for term: b_minus_a = beta - alpha, y_minus_alpha =
      ////  y - alpha, the sum of log(y_minus_alpha / b_minus_a), the partials inv(y_minus_alpha), (y - beta) /
      ////  (b_minus_a y_minus_alpha), inv(-b_minus_a) (a scalar's partial the sum of its rows, which is Stan's size(...)
      ////  factors); its to_ref intermediates held in the one workspace of the chunks, taken once and reused for every
      ////  chunk. A chunk after a failed check or a y outside [alpha, beta] takes no maths, as Stan throws or returns
      ////  first)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_b_minus_a, w_y_minus_alpha;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            //// (Stan's checks: y not nan, alpha finite, beta finite, beta greater than alpha)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity))
                               && every_one_of((beta_val > -infinity) && (beta_val < infinity))
                               && every_one_of(beta_val > alpha_val);
            if (!every_row_checks) continue;
            //// (Stan's minus infinity for a y outside [alpha, beta])
            a_y_is_outside = a_y_is_outside || any_one_of(y_val < alpha_val) || any_one_of(beta_val < y_val);
            if (a_y_is_outside) continue;
            const auto b_minus_a = w_b_minus_a.hold(beta_val - alpha_val, m);
            const auto y_minus_alpha = w_y_minus_alpha.hold(y_val - alpha_val, m);
            cdf_log += sum_of_the_chunk(log_of(y_minus_alpha / b_minus_a), m);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            //// (cut SQ1i: y with y and alpha numbers, and beta with alpha and beta numbers, take stock's one product after
            ////  the chunks, below, not a chunk's d * m)
            if (y_takes_it_here && (y_o.is_a_column || alpha_o.is_a_column)) {
                  take_the_partials_of_the_chunk(y_o, s, m, 1.0 / y_minus_alpha);
            }
            if (alpha_takes_it_here) {
                  take_the_partials_of_the_chunk(alpha_o, s, m, (y_val - beta_val) / (b_minus_a * y_minus_alpha));
            }
            if (beta_takes_it_here && (alpha_o.is_a_column || beta_o.is_a_column)) {
                  take_the_partials_of_the_chunk(beta_o, s, m, 1.0 / (-b_minus_a));
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's lines above)
            if (column_added_in_the_forward != nullptr) {
                  if (column_added_in_the_forward == &y_o) {
                        y_o.add_the_partials_of_the_rows(s, m, 1.0 / y_minus_alpha);
                  } else if (column_added_in_the_forward == &alpha_o) {
                        alpha_o.add_the_partials_of_the_rows(s, m, (y_val - beta_val) / (b_minus_a * y_minus_alpha));
                  } else {
                        beta_o.add_the_partials_of_the_rows(s, m, 1.0 / (-b_minus_a));
                  }
                  rows_added_in_the_forward = s + m;
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double alpha_val = alpha_o.value(n);
                  const double beta_val = beta_o.value(n);
                  //// (Stan's checks: y not nan, alpha finite, beta finite, beta greater than alpha; a row that fails
                  ////  one is not run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_val) || !std::isfinite(alpha_val) || !std::isfinite(beta_val)
                      || !(beta_val > alpha_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's minus infinity for a y outside [alpha, beta])
                  if (y_val < alpha_val || beta_val < y_val) {
                        a_y_is_outside = true;
                  }
                  const double b_minus_a = beta_val - alpha_val;
                  const double y_minus_alpha = y_val - alpha_val;
                  cdf_log += std::log(y_minus_alpha / b_minus_a);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(n, 1.0 / y_minus_alpha);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(n, (y_val - beta_val) / (b_minus_a * y_minus_alpha));
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(n, 1.0 / (-b_minus_a));
                  }
            }
      }
      //// (cut SQ1i: stock's one products (:76-79, :86-91): y's size(beta) * inv(y_minus_alpha) with y and alpha numbers,
      ////  beta's inv(-b_minus_a) * size(y) with alpha and beta numbers; a size of 1 gives stock's other branch)
      if (y_takes_it_here && !y_o.is_a_column && !alpha_o.is_a_column) {
            y_o.partial_of_the_scalar += static_cast<double>(stan::math::size(beta)) * (1.0 / (y_o.value(0) - alpha_o.value(0)));
      }
      if (beta_takes_it_here && !alpha_o.is_a_column && !beta_o.is_a_column) {
            beta_o.partial_of_the_scalar += (1.0 / (-(beta_o.value(0) - alpha_o.value(0)))) * static_cast<double>(stan::math::size(y));
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Lower bound parameter", stan::math::value_of(alpha));
            stan::math::check_finite(function, "Upper bound parameter", stan::math::value_of(beta));
            stan::math::check_greater(function, "Upper bound parameter", stan::math::value_of(beta),
                                      stan::math::value_of(alpha));
      }
      if (a_y_is_outside) {
            //// (cut FWP1-FW: the minus-infinity return makes no node, so the one column's partials the forward put into
            ////  the block's gradient, rows [0, rows_added_in_the_forward), are taken back chunk by chunk, as
            ////  lognormal_lpdf.hpp's take-back: worked out again as the forward did and subtracted; an assigned row goes
            ////  back to 0, a row another writer had added into may differ in its last bit, harmless as the proposal is
            ////  rejected)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  for (long s = 0; s < rows_added_in_the_forward; s += rows_of_a_chunk) {
                        const long m = std::min(rows_added_in_the_forward - s, rows_of_a_chunk);
                        fill_the_rows_of(y_o, y, s, m);
                        fill_the_rows_of(alpha_o, alpha, s, m);
                        fill_the_rows_of(beta_o, beta, s, m);
                        const auto y_val = values_of_the_chunk(y_o, y, s, m);
                        const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
                        const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
                        const auto b_minus_a = w_b_minus_a.hold(beta_val - alpha_val, m);
                        const auto y_minus_alpha = w_y_minus_alpha.hold(y_val - alpha_val, m);
                        Eigen::Map<Eigen::Array<double, -1, 1>> gradient_of_the_chunk(c.block_gradient + s, m);
                        if (&c == &y_o) {
                              gradient_of_the_chunk -= 1.0 / y_minus_alpha;
                        } else if (&c == &alpha_o) {
                              gradient_of_the_chunk -= (y_val - beta_val) / (b_minus_a * y_minus_alpha);
                        } else {
                              gradient_of_the_chunk -= 1.0 / (-b_minus_a);
                        }
                  }
            }
            //// (Stan's explicit result: minus infinity, no gradient)
            return stan::math::var(stan::math::negative_infinity());
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of uniform_lcdf, as the chunk loop above takes them (prim/prob/uniform_lcdf.hpp :65-84):
            ////  b_minus_a = beta - alpha, y_minus_alpha = y - alpha: 1 / y_minus_alpha for y, (y - beta) / (b_minus_a
            ////  y_minus_alpha) for alpha, -1 / b_minus_a for beta; the operands' values from their own records, nothing
            ////  captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double beta_val = beta_r.value(n);
                        const double b_minus_a = beta_val - alpha_val;
                        const double y_minus_alpha = y_val - alpha_val;
                        if (y_room != nullptr) y_room[n - s] = 1.0 / y_minus_alpha;
                        if (alpha_room != nullptr) alpha_room[n - s] = (y_val - beta_val) / (b_minus_a * y_minus_alpha);
                        if (beta_room != nullptr) beta_room[n - s] = 1.0 / (-b_minus_a);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
