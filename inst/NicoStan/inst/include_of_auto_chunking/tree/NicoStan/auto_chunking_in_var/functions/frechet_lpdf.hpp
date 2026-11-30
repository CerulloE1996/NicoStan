#pragma once
//// frechet_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/frechet_lpdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions (log(y),
//// pow(sigma / y, alpha), the summands, log(sigma) and the partials) on the chunk's view of the operands
//// (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken once and reused for
//// every chunk; a scalar operand is a number in them, its terms one number a chunk, never one a row. The forward runs
//// the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk
//// by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> frechet_lpdf_by_chunks(const T_y& y,
                                                                  const T_shape& alpha,
                                                                  const T_scale& sigma) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::pow;
      static constexpr const char* function = "frechet_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, sigma));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (cut KD3: kind 3 for the columns of vars when they outnumber the number columns kind 3 copies and their
      ////  partials of R would take more bytes than a chunk of the calculator, the densities' own rule (inv_gamma_lpdf.hpp
      ////  :34-46); the reverse works the chunk's partials out again from the values)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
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
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / max_size(...))
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
      constexpr bool alpha_sigma_summand = include_summand<propto, T_shape, T_scale>::value;
      constexpr bool y_is_a_column = !stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool alpha_is_a_column = !stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (a scalar operand: its log once, as Stan's log(y_val), log(sigma_val) of a scalar, for the summands of scalars
      ////  only at the end)
      const double log_y_of_a_scalar = y_o.is_a_column ? 0.0 : std::log(y_o.number);
      const double log_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : std::log(sigma_o.number);
      // const double inv_alpha_of_a_scalar = (alpha_has_vars && !alpha_o.is_a_column) ? inv(alpha_o.number) : 0.0;
      //// (Stan's pow of numbers or of a chunk's arrays: Stan's prim pow of containers is apply_scalar_binary of the
      ////  scalar pow, std::pow, on each element)
      const auto pow_of = [](const auto& a, const auto& b) {
            using A = std::decay_t<decltype(a)>;
            using B = std::decay_t<decltype(b)>;
            if constexpr (std::is_arithmetic<A>::value && std::is_arithmetic<B>::value) {
                  return std::pow(static_cast<double>(a), static_cast<double>(b));
            } else if constexpr (std::is_arithmetic<A>::value) {
                  const double a_number = static_cast<double>(a);
                  return b.unaryExpr([a_number](const double x) { return std::pow(a_number, x); });
            } else if constexpr (std::is_arithmetic<B>::value) {
                  const double b_number = static_cast<double>(b);
                  return a.unaryExpr([b_number](const double x) { return std::pow(x, b_number); });
            } else {
                  return a.binaryExpr(b, [](const double x, const double z) { return std::pow(x, z); });
            }
      };
      double sum_pow = 0.0;
      double sum_log_alpha = 0.0;
      double sum_alpha_log_y = 0.0;
      double sum_alpha_log_sigma = 0.0;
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
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_sigma_div_y_pow_alpha, w_log_sigma;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y positive; alpha positive finite; sigma positive finite (between the bounds, so not
            ////  nan))
            every_row_checks = every_row_checks && every_one_of(y_val > 0.0)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            const auto sigma_div_y_pow_alpha = w_sigma_div_y_pow_alpha.hold(pow_of(sigma_val / y_val, alpha_val), n);
            sum_pow += sum_of_the_chunk(sigma_div_y_pow_alpha, n);
            if constexpr (alpha_summand && alpha_is_a_column) {
                  sum_log_alpha += sum_of_the_chunk(log_of(alpha_val), n);
            }
            if constexpr (y_alpha_summand && (y_is_a_column || alpha_is_a_column)) {
                  sum_alpha_log_y += sum_of_the_chunk((alpha_val + 1.0) * log_y, n);
            }
            //// (Stan's partials: d/dalpha = 1 / alpha + (1 - (sigma / y)^alpha) (log(sigma) - log(y)), with the
            ////  alpha, sigma summand; d/dy = (alpha (sigma / y)^alpha - (alpha + 1)) / y; d/dsigma = alpha / sigma
            ////  (1 - (sigma / y)^alpha))
            if constexpr (alpha_sigma_summand) {
                  const auto log_sigma = w_log_sigma.hold(log_of(sigma_val), n);
                  if constexpr (alpha_is_a_column || sigma_is_a_column) {
                        sum_alpha_log_sigma += sum_of_the_chunk(alpha_val * log_sigma, n);
                  }
                  //// (cut IL1i: stock's int 1s in the three partials (:93-104), so a one-number operand's sum has stock's
                  ////  flags; the values are the same)
                  if constexpr (alpha_has_vars) {
                        take_the_partials_of_the_chunk(
                            alpha_o, s, n, 1.0 / alpha_val + (1 - sigma_div_y_pow_alpha) * (log_sigma - log_y));
                        //// (cut FWP1-FW: alpha the one column, its partials of the chunk into the block's gradient)
                        if (column_added_in_the_forward == &alpha_o) {
                              alpha_o.add_the_partials_of_the_rows(s, n, 1.0 / alpha_val + (1.0 - sigma_div_y_pow_alpha) * (log_sigma - log_y));
                        }
                  }
            }
            if constexpr (y_has_vars) {
                  take_the_partials_of_the_chunk(y_o, s, n,
                                                 (alpha_val * sigma_div_y_pow_alpha - (alpha_val + 1)) / y_val);
            }
            if constexpr (sigma_has_vars) {
                  take_the_partials_of_the_chunk(sigma_o, s, n, alpha_val / sigma_val * (1 - sigma_div_y_pow_alpha));
            }
            //// (cut FWP1-FW: y or sigma the one column, its partials of the chunk into the block's gradient, Stan's
            ////  (alpha (sigma / y)^alpha - (alpha + 1)) / y for y and alpha / sigma (1 - (sigma / y)^alpha) for sigma)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, n, (alpha_val * sigma_div_y_pow_alpha - (alpha_val + 1.0)) / y_val);
            } else if (column_added_in_the_forward == &sigma_o) {
                  sigma_o.add_the_partials_of_the_rows(s, n, alpha_val / sigma_val * (1.0 - sigma_div_y_pow_alpha));
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(alpha_o, alpha, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double alpha_i = alpha_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             //// (Stan's checks: y positive; alpha positive finite; sigma positive finite)
      //             every_row_checks = every_row_checks && y_i > 0 && std::isfinite(alpha_i) && alpha_i > 0
      //                 && std::isfinite(sigma_i) && sigma_i > 0;
      //             const double log_y_i = y_o.is_a_column ? std::log(y_i) : log_y_of_a_scalar;
      //             const double sigma_div_y_pow_alpha_i = pow(sigma_i / y_i, alpha_i);
      //             sum_pow += sigma_div_y_pow_alpha_i;
      //             if constexpr (alpha_summand) {
      //                   if (alpha_o.is_a_column) sum_log_alpha += std::log(alpha_i);
      //             }
      //             if constexpr (y_alpha_summand) {
      //                   if (y_o.is_a_column || alpha_o.is_a_column) sum_alpha_log_y += (alpha_i + 1.0) * log_y_i;
      //             }
      //             if constexpr (alpha_sigma_summand) {
      //                   const double log_sigma_i = sigma_o.is_a_column ? std::log(sigma_i) : log_sigma_of_a_scalar;
      //                   if (alpha_o.is_a_column || sigma_o.is_a_column) sum_alpha_log_sigma += alpha_i * log_sigma_i;
      //                   if constexpr (alpha_has_vars) {
      //                         const double inv_alpha_i = alpha_o.is_a_column ? inv(alpha_i) : inv_alpha_of_a_scalar;
      //                         alpha_o.take_the_partial(i, inv_alpha_i
      //                                                         + (1 - sigma_div_y_pow_alpha_i) * (log_sigma_i - log_y_i));
      //                   }
      //             }
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(i, (alpha_i * sigma_div_y_pow_alpha_i - (alpha_i + 1)) / y_i);
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, alpha_i / sigma_i * (1 - sigma_div_y_pow_alpha_i));
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const double N = static_cast<double>(R);
      if constexpr (alpha_summand) {
            if (!alpha_o.is_a_column) sum_log_alpha = std::log(alpha_o.number) * N;
      }
      if constexpr (y_alpha_summand) {
            if (!y_o.is_a_column && !alpha_o.is_a_column) {
                  sum_alpha_log_y = (alpha_o.number + 1.0) * log_y_of_a_scalar * N;
            }
      }
      if constexpr (alpha_sigma_summand) {
            if (!alpha_o.is_a_column && !sigma_o.is_a_column) {
                  sum_alpha_log_sigma = alpha_o.number * log_sigma_of_a_scalar * N;
            }
      }
      //// (cut SN1f, cdb946f3's 20:0x: stock's sum(term) * N / size, left to right (:73-81); a column arm's carried sum
      ////  takes its * N / size here, a one-number arm is already stock's one term * N / 1)
      if constexpr (alpha_summand) {
            if (alpha_o.is_a_column) sum_log_alpha = sum_log_alpha * N / static_cast<double>(stan::math::size(alpha));
      }
      if constexpr (y_alpha_summand) {
            if (y_o.is_a_column || alpha_o.is_a_column) {
                  sum_alpha_log_y = sum_alpha_log_y * N / static_cast<double>(stan::math::max_size(y, alpha));
            }
      }
      if constexpr (alpha_sigma_summand) {
            if (alpha_o.is_a_column || sigma_o.is_a_column) {
                  sum_alpha_log_sigma = sum_alpha_log_sigma * N / static_cast<double>(stan::math::max_size(alpha, sigma));
            }
      }
      double logp = -sum_pow;
      if constexpr (alpha_summand) logp += sum_log_alpha;
      if constexpr (y_alpha_summand) logp -= sum_alpha_log_y;
      if constexpr (alpha_sigma_summand) logp += sum_alpha_log_sigma;
      if (kind_of_the_partials == 3) {
            //// (cut KD3: Stan's partials as the forward takes them (:107-117), worked out again chunk by chunk, every
            ////  kind-3 column at once: (sigma / y)^alpha and the two logs once an element; d/dalpha = 1 / alpha
            ////  + (1 - (sigma / y)^alpha) (log(sigma) - log(y)), d/dy = (alpha (sigma / y)^alpha - (alpha + 1)) / y,
            ////  d/dsigma = alpha / sigma (1 - (sigma / y)^alpha); the operands' values read from their own records)
            //// (cut KL1fr: the lines run stock's to_ref sequence into the forward's own pieces, as CF1emn: log_y,
            ////  sigma_div_y_pow_alpha (Stan's std::pow on each element), log_sigma (Eigen's log) when alpha's room is asked;
            ////  then y, sigma and alpha, in that order, each into its own room, a held column copied first into its own
            ////  room. The row loop of std::log before, kept below, no longer reached)
            const auto lines = [pow_of, piece_of_log_y = w_log_y, piece_of_sigma_div_y_pow_alpha = w_sigma_div_y_pow_alpha, piece_of_log_sigma = w_log_sigma](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long n,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const long m = n;
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!alpha_is_held_here || alpha_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || alpha_room != nullptr || sigma_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("frechet_lpdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) sigma_room[i] = sigma_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_alpha = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("frechet_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& sigma_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val / y_val + alpha_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("frechet_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto log_y = into_its_piece(piece_of_log_y, log_of(y_val));
                                    const auto sigma_div_y_pow_alpha = into_its_piece(piece_of_sigma_div_y_pow_alpha, pow_of(sigma_val / y_val, alpha_val));
                                    //// (cut KL1fr b: log_sigma held before any room is written, as a held sigma is read from
                                    ////  its own room; stock's to_ref_if, taken at run time as hold_if: written into its
                                    ////  piece only when alpha's line is asked; a number stays a number)
                                    const bool alpha_takes_its_line = alpha_room != nullptr;
                                    const auto into_its_piece_if = [&](const bool take, const workspace_of_a_chunk& piece, const auto& e) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                                return static_cast<double>(e);
                                          } else {
                                                if (take) return into_its_piece(piece, e);
                                                return array_of_a_chunk(piece.place, m);
                                          }
                                    };
                                    const auto log_sigma = into_its_piece_if(alpha_takes_its_line, piece_of_log_sigma, log_of(sigma_val));
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = (alpha_val * sigma_div_y_pow_alpha - (alpha_val + 1.0)) / y_val;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = alpha_val / sigma_val * (1.0 - sigma_div_y_pow_alpha);
                                    }
                                    if (alpha_takes_its_line) {
                                          partials_of_a_chunk(alpha_room, m) = (1.0 / alpha_val) + (1.0 - sigma_div_y_pow_alpha) * (log_sigma - log_y);
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& alpha_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, sigma_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_sigma(y_val, array_of_a_chunk(values_of_alpha, m));
                              } else {
                                    with_sigma(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  for (long i = s; i < s + 0; i++) {
                        const double y_i = y_r.value(i);
                        const double alpha_i = alpha_r.value(i);
                        const double sigma_i = sigma_r.value(i);
                        const double sigma_div_y_pow_alpha_i = std::pow(sigma_i / y_i, alpha_i);
                        if (rooms[1] != nullptr) {
                              rooms[1][i - s] = 1.0 / alpha_i + (1.0 - sigma_div_y_pow_alpha_i) * (std::log(sigma_i) - std::log(y_i));
                        }
                        if (rooms[0] != nullptr) {
                              rooms[0][i - s] = (alpha_i * sigma_div_y_pow_alpha_i - (alpha_i + 1.0)) / y_i;
                        }
                        if (rooms[2] != nullptr) {
                              rooms[2][i - s] = alpha_i / sigma_i * (1.0 - sigma_div_y_pow_alpha_i);
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
