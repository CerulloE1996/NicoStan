#pragma once
//// exponential_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/exponential_lpdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions
//// (sum(log(beta)), sum(beta y), the partials -beta and inv(beta) - y) on the chunk's view of the operands
//// (values_of_the_chunk); a scalar operand is a number in them, its terms one number a chunk, never one a row. The
//// forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_inv_scale>
stan::return_type_t<T_y, T_inv_scale> exponential_lpdf_by_chunks(const T_y& y,
                                                                 const T_inv_scale& beta) {

      using stan::math::include_summand;
      using stan::math::inv;
      static constexpr const char* function = "exponential_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_inv_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1: y, beta)
      operand_run_by_chunks o[2] = {operand_of(y, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * max_size(...) / size(...))
      constexpr bool beta_summand = include_summand<propto, T_inv_scale>::value;
      constexpr bool y_beta_summand = include_summand<propto, T_y, T_inv_scale>::value;
      constexpr bool beta_is_a_column = !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value;
      //// (a scalar beta: 1 / beta once, as Stan's inv(beta_val) of a scalar)
      // const double inv_beta_of_a_scalar = (beta_has_vars && !beta_o.is_a_column) ? inv(beta_o.number) : 0.0;
      double sum_log_beta = 0.0;
      double sum_beta_y = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first written,
      ////  else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : beta_o;
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y nonnegative; beta positive finite (between the bounds, so not nan))
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            if constexpr (beta_summand && beta_is_a_column) {
                  sum_log_beta += sum_of_the_chunk(log_of(beta_val), n);
            }
            if constexpr (y_beta_summand) {
                  sum_beta_y += sum_of_the_chunk(beta_val * y_val, n);
            }
            //// (Stan's partials: d/dy = -beta; d/dbeta = 1 / beta - y)
            if constexpr (y_has_vars) {
                  take_the_partials_of_the_chunk(y_o, s, n, -beta_val);
            }
            if constexpr (beta_has_vars) {
                  take_the_partials_of_the_chunk(beta_o, s, n, 1.0 / beta_val - y_val);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -beta for y
            ////  and 1 / beta - y for beta, assigned where first written, else added)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, -beta_val);
                  } else {
                        c.add_the_partials_of_the_rows(s, n, 1.0 / beta_val - y_val);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(beta_o, beta, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double beta_i = beta_o.value(i);
      //             //// (Stan's checks: y nonnegative; beta positive finite)
      //             every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(beta_i) && beta_i > 0;
      //             if constexpr (beta_summand) {
      //                   if (beta_o.is_a_column) sum_log_beta += std::log(beta_i);
      //             }
      //             if constexpr (y_beta_summand) {
      //                   if (y_o.is_a_column || beta_o.is_a_column) sum_beta_y += beta_i * y_i;
      //             }
      //             //// (Stan's partials: d/dy = -beta; d/dbeta = 1 / beta - y)
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(i, -beta_i);
      //             }
      //             if constexpr (beta_has_vars) {
      //                   const double inv_beta_i = beta_o.is_a_column ? inv(beta_i) : inv_beta_of_a_scalar;
      //                   beta_o.take_the_partial(i, inv_beta_i - y_i);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      const double N = static_cast<double>(R);
      if constexpr (beta_summand) {
            if (!beta_o.is_a_column) sum_log_beta = std::log(beta_o.number) * N;
      }
      if constexpr (y_beta_summand) {
            if (!y_o.is_a_column && !beta_o.is_a_column) sum_beta_y = beta_o.number * y_o.number;
      }
      double logp = 0.0;
      //// (cut SN1e, cdb946f3's 22:0x: stock's sum(log(beta)) * max_size(y, beta) / size(beta) (:78), left to right; a
      ////  column beta's carried sum takes it here, a one-number beta is already stock's log(beta) N; the line before,
      ////  kept)
      // if constexpr (beta_summand) logp = sum_log_beta;
      if constexpr (beta_summand) {
            logp = beta_o.is_a_column ? sum_log_beta * static_cast<double>(stan::math::max_size(y, beta))
                                            / static_cast<double>(stan::math::size(beta))
                                      : sum_log_beta;
      }
      if constexpr (y_beta_summand) logp -= sum_beta_y;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exponential_lpdf, as the chunk loop above takes them: -beta for y, 1 / beta - y for
            ////  beta (prim/prob/exponential_lpdf.hpp :88-99); the operands' values read from their own records in the
            ////  store, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& beta_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const beta_room = rooms[1];
                  //// (cut EX5, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then stock's
                  ////  -beta_val and inv(beta_val) - y_val (prim/prob/exponential_lpdf.hpp :93-104) into the rooms. A column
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
                  if (m > 0) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(beta_r, [&](const auto& beta_v) {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_v)>>::value) {
                                          if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m).setConstant(-beta_v);
                                          the_chunk_is_done = beta_room == nullptr;
                                    } else {
                                          if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -beta_v;
                                          if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = beta_v.inverse() - y_v;
                                          the_chunk_is_done = true;
                                    }
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double beta_dbl = beta_r.value(n);
                        if (y_room != nullptr) y_room[n - s] = -beta_dbl;
                        if (beta_room != nullptr) beta_room[n - s] = 1.0 / beta_dbl - y_r.value(n);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
