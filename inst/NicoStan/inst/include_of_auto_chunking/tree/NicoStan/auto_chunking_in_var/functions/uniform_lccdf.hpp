#pragma once
//// uniform_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/uniform_lccdf.hpp, term for term (ccdf_log_n = 1 - (y - alpha) / (beta -
//// alpha), the sum of its logs, y's 1 / (-(beta - alpha) ccdf_log_n), rep_deriv = 1 / ((beta - alpha)^2
//// ccdf_log_n), alpha's (beta - y) rep_deriv, beta's (y - alpha) rep_deriv), one row at a time, written into the
//// store of the evaluation made once instead of the containers Stan makes; Stan's 0 when a y lies outside
//// [alpha, beta]. The forward runs chunk by chunk, the chunk the calculator's (chunk_size_of); the one node's reverse
//// adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_lccdf_by_chunks(const T_y& y,
                                                                const T_low& alpha,
                                                                const T_high& beta) {

      static constexpr const char* function = "uniform_lccdf";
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
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      bool a_y_is_outside = false;
      //// (Stan's own Eigen body of uniform_lccdf on each chunk, term for term: b_minus_a = beta_val - alpha_val,
      ////  ccdf_log_n = 1 - (y_val - alpha_val) / b_minus_a, the sum of log(ccdf_log_n), y's inv(-b_minus_a ccdf_log_n),
      ////  rep_deriv = inv(b_minus_a b_minus_a ccdf_log_n), alpha's (beta_val - y_val) rep_deriv, beta's (y_val -
      ////  alpha_val) rep_deriv; its to_ref intermediates held in the one workspace of the chunks, taken once and reused
      ////  for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_b_minus_a, w_ccdf_log_n, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            //// (Stan's checks: y not NaN, alpha finite, beta finite, beta greater than alpha; Stan's 0 for a y outside
            ////  [alpha, beta])
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity))
                               && every_one_of((beta_val > -infinity) && (beta_val < infinity))
                               && every_one_of(beta_val > alpha_val);
            a_y_is_outside = a_y_is_outside || any_one_of(y_val < alpha_val) || any_one_of(beta_val < y_val);
            const auto b_minus_a = w_b_minus_a.hold(beta_val - alpha_val, m);
            const auto ccdf_log_n = w_ccdf_log_n.hold(1.0 - (y_val - alpha_val) / b_minus_a, m);
            ccdf_log += sum_of_the_chunk(log_of(ccdf_log_n), m);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here) {
                  take_the_partials_of_the_chunk(y_o, s, m, 1.0 / (-b_minus_a * ccdf_log_n));
            }
            if (alpha_takes_it_here || beta_takes_it_here) {
                  const auto rep_deriv = w_rep_deriv.hold(1.0 / (b_minus_a * b_minus_a * ccdf_log_n), m);
                  if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, m, (beta_val - y_val) * rep_deriv);
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, m, (y_val - alpha_val) * rep_deriv);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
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
                  //// (Stan's 0 for a y outside [alpha, beta])
                  if (y_val < alpha_val || beta_val < y_val) {
                        a_y_is_outside = true;
                  }
                  const double b_minus_a = beta_val - alpha_val;
                  const double ccdf_log_n = 1 - (y_val - alpha_val) / b_minus_a;
                  ccdf_log += std::log(ccdf_log_n);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(n, 1.0 / (-b_minus_a * ccdf_log_n));
                  }
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        const double rep_deriv = 1.0 / (b_minus_a * b_minus_a * ccdf_log_n);
                        if constexpr (alpha_has_vars) {
                              alpha_o.take_the_partial(n, (beta_val - y_val) * rep_deriv);
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(n, (y_val - alpha_val) * rep_deriv);
                        }
                  }
            }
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
            //// (Stan's explicit result: 0, no gradient)
            return stan::math::var(0.0);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of uniform_lccdf, as the chunk loop above takes them (prim/prob/uniform_lccdf.hpp :71-81):
            ////  b_minus_a = beta - alpha, ccdf_log_n = 1 - (y - alpha) / b_minus_a, rep_deriv = 1 / (b_minus_a^2
            ////  ccdf_log_n): 1 / (-b_minus_a ccdf_log_n) for y, (beta - y) rep_deriv for alpha, (y - alpha) rep_deriv for
            ////  beta; the operands' values from their own records, nothing captured)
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
                  //// (cut EX5i, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/uniform_lccdf.hpp :73-90) into the rooms, all doubles. A column
                  ////  with no plain values keeps the loop below)
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  const auto inverse_of = [](const auto& e) {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                              return 1.0 / static_cast<double>(e);
                        } else {
                              return e.inverse();
                        }
                  };
                  if (m > 0) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(alpha_r, [&](const auto& alpha_v) {
                                    view_of(beta_r, [&](const auto& beta_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(alpha_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(beta_v)>>::value)) {
                                                const auto b_minus_a = beta_v - alpha_v;
                                                const auto ccdf_log_n = 1.0 - (y_v - alpha_v) / b_minus_a;
                                                if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = inverse_of(-b_minus_a * ccdf_log_n);
                                                if (alpha_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                          = (beta_v - y_v) * inverse_of(b_minus_a * b_minus_a * ccdf_log_n);
                                                }
                                                if (beta_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m)
                                                          = (y_v - alpha_v) * inverse_of(b_minus_a * b_minus_a * ccdf_log_n);
                                                }
                                                the_chunk_is_done = true;
                                          }
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double beta_val = beta_r.value(n);
                        const double b_minus_a = beta_val - alpha_val;
                        const double ccdf_log_n = 1.0 - (y_val - alpha_val) / b_minus_a;
                        const double rep_deriv = 1.0 / (b_minus_a * b_minus_a * ccdf_log_n);
                        if (y_room != nullptr) y_room[n - s] = 1.0 / (-b_minus_a * ccdf_log_n);
                        if (alpha_room != nullptr) alpha_room[n - s] = (beta_val - y_val) * rep_deriv;
                        if (beta_room != nullptr) beta_room[n - s] = (y_val - alpha_val) * rep_deriv;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
