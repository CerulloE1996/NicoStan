#pragma once
//// weibull_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/weibull_lccdf.hpp, term for term (pow_n = (y / sigma)^alpha, the log ccdf
//// -sum(pow_n), y's -alpha / y pow_n, alpha's -log(y / sigma) pow_n, sigma's alpha / sigma pow_n), one row at a time,
//// written into the store of the evaluation made once instead of the containers Stan makes. The forward runs chunk by
//// chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk
//// by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (Stan's pow of a chunk, as apply_scalar_binary runs it: std::pow on each pair of elements, a number paired with
////  every element; two numbers take std::pow)
template <typename A, typename B>
inline auto pow_of_weibull_lccdf(const A& a,
                                 const B& b) {

      constexpr bool a_is_a_number = std::is_arithmetic<std::decay_t<A>>::value;
      constexpr bool b_is_a_number = std::is_arithmetic<std::decay_t<B>>::value;
      if constexpr (a_is_a_number && b_is_a_number) {
            return std::pow(static_cast<double>(a), static_cast<double>(b));
      } else if constexpr (b_is_a_number) {
            const double p = static_cast<double>(b);
            return a.unaryExpr([p](const double x) { return std::pow(x, p); });
      } else if constexpr (a_is_a_number) {
            const double base = static_cast<double>(a);
            return b.unaryExpr([base](const double x) { return std::pow(base, x); });
      } else {
            return a.binaryExpr(b, [](const double x, const double p) { return std::pow(x, p); });
      }

}

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lccdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_scale& sigma) {

      using std::pow;
      static constexpr const char* function = "weibull_lccdf";
      const long R = static_cast<long>(stan::math::max_size(y, alpha, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of weibull_lccdf on each chunk, term for term: pow_n = pow(y_val / sigma_val,
      ////  alpha_val), the log ccdf -sum(pow_n), the partials -alpha_val / y_val pow_n, -log(y_val / sigma_val) pow_n
      ////  and alpha_val / sigma_val pow_n; pow_n held in the one workspace of the chunks, taken once and reused for
      ////  every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_pow_n;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y nonnegative, alpha positive finite, sigma positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto pow_n = w_pow_n.hold(pow_of_weibull_lccdf(y_val / sigma_val, alpha_val), m);
            ccdf_log -= sum_of_the_chunk(pow_n, m);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here) {
                  take_the_partials_of_the_chunk(y_o, s, m, -alpha_val / y_val * pow_n);
            }
            if (alpha_takes_it_here) {
                  take_the_partials_of_the_chunk(alpha_o, s, m, -log_of(y_val / sigma_val) * pow_n);
            }
            if (sigma_takes_it_here) {
                  take_the_partials_of_the_chunk(sigma_o, s, m, alpha_val / sigma_val * pow_n);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's lines above)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, m, -alpha_val / y_val * pow_n);
            } else if (column_added_in_the_forward == &alpha_o) {
                  alpha_o.add_the_partials_of_the_rows(s, m, -log_of(y_val / sigma_val) * pow_n);
            } else if (column_added_in_the_forward == &sigma_o) {
                  sigma_o.add_the_partials_of_the_rows(s, m, alpha_val / sigma_val * pow_n);
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double alpha_val = alpha_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  //// (Stan's checks: y nonnegative, alpha positive finite, sigma positive finite; a row that fails one
                  ////  is not run, and Stan's own checks throw after the chunks)
                  if (!(y_val >= 0) || !(alpha_val > 0) || !std::isfinite(alpha_val) || !(sigma_val > 0)
                      || !std::isfinite(sigma_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double pow_n = pow(y_val / sigma_val, alpha_val);
                  ccdf_log -= pow_n;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(n, -alpha_val / y_val * pow_n);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(n, -std::log(y_val / sigma_val) * pow_n);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(n, alpha_val / sigma_val * pow_n);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of weibull_lccdf, as the chunk loop above takes them (prim/prob/weibull_lccdf.hpp
            ////  :65-76): pow_n = pow(y / sigma, alpha): -alpha / y pow_n for y, -log(y / sigma) pow_n for alpha, alpha /
            ////  sigma pow_n for sigma; the operands' values from their own records, nothing captured)
            //// (cut KL1lc, cdb946f3's KL1: the lines keep the place of the forward's own piece w_pow_n, a chunk-long
            ////  room of the evaluation's store the forward is done with, and run stock's to_ref pow_n in it)
            // const auto lines = [](const operand_run_by_chunks* operands,
            const auto lines = [room_of_pow_n = w_pow_n.place](const operand_run_by_chunks* operands,
                                                               const long s,
                                                               const long m,
                                                               double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut KL1lc: stock's body on the chunk, :65-76. pow_n = pow(y_val / sigma_val, alpha_val) held, std::pow
                  ////  each as apply_scalar_binary; then each partial its own Eigen assignment: -alpha / y pow_n, -log(y /
                  ////  sigma) pow_n (Eigen's log of the array, std::log of two numbers), alpha / sigma pow_n. A one-number
                  ////  operand is its double)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr)
                                                    && (!sigma_r.is_a_column || sigma_r.plain_values != nullptr);
                  if (m > 0 && every_value_is_plain && room_of_pow_n != nullptr) {
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& sigma_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(pow_of_weibull_lccdf(y_val / sigma_val, alpha_val))>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("weibull_lccdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(room_of_pow_n, m);
                                    pow_n = pow_of_weibull_lccdf(y_val / sigma_val, alpha_val);
                                    if (y_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -alpha_val / y_val * pow_n;
                                    }
                                    if (alpha_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val / sigma_val)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -std::log(y_val / sigma_val) * pow_n;
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -(y_val / sigma_val).log() * pow_n;
                                          }
                                    }
                                    if (sigma_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = alpha_val / sigma_val * pow_n;
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& alpha_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(sigma_r.plain_values + s, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, sigma_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_sigma(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_r.plain_values + s, m));
                              } else {
                                    with_sigma(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut KL1lc b, KL1lpt b's form: with y or sigma a column and alpha's room asked for, each row's y / sigma
                  ////  goes into alpha's room and its pow_n into the forward's piece, then alpha's line -log(y / sigma) pow_n
                  ////  runs over the chunk with Eigen's log, as stock; the other lines are arithmetic, row by row)
                  const bool alpha_by_the_pieces = m > 0 && alpha_room != nullptr && (y_r.is_a_column || sigma_r.is_a_column)
                                                   && room_of_pow_n != nullptr;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double sigma_val = sigma_r.value(n);
                        const double pow_n = std::pow(y_val / sigma_val, alpha_val);
                        if (y_room != nullptr) y_room[n - s] = -alpha_val / y_val * pow_n;
                        // if (alpha_room != nullptr) alpha_room[n - s] = -std::log(y_val / sigma_val) * pow_n;
                        if (alpha_by_the_pieces) {
                              alpha_room[n - s] = y_val / sigma_val;
                              room_of_pow_n[n - s] = pow_n;
                        } else if (alpha_room != nullptr) {
                              alpha_room[n - s] = -std::log(y_val / sigma_val) * pow_n;
                        }
                        if (sigma_room != nullptr) sigma_room[n - s] = alpha_val / sigma_val * pow_n;
                  }
                  if (alpha_by_the_pieces) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> alpha_line(alpha_room, m);
                        alpha_line = -alpha_line.log() * Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_pow_n, m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
