#pragma once
//// loglogistic_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/loglogistic_lpdf.hpp, term for term and in its order, written into the
//// store of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/loglogistic_lpdf_declared.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (Stan's pow of a chunk, as apply_scalar_binary runs it: std::pow on each pair of elements, a number paired with
////  every element; two numbers take std::pow)
template <typename A, typename B>
inline auto pow_of_loglogistic_lpdf(const A& a,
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

template <bool propto, typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> loglogistic_lpdf_by_chunks(const T_y& y,
                                                                      const T_scale& alpha,
                                                                      const T_shape& beta) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::pow;
      static constexpr const char* function = "loglogistic_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", alpha, "Shape parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>()
          + bytes_of_a_row_of<T_shape>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; the alpha, beta summand of scalars
      ////  only is Stan's one value N * (...) / N_alpha_beta)
      constexpr bool alpha_beta_summand = include_summand<propto, T_scale, T_shape>::value;
      const double N = static_cast<double>(R);
      const double N_alpha_beta = static_cast<double>(stan::math::max_size(alpha, beta));
      double sum_beta_minus_one_log_y_minus_two_log_log1_arg = 0.0;
      double sum_alpha_beta = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of loglogistic_lpdf on each chunk, term for term and in its order: inv_alpha,
      ////  y_div_alpha, y_div_alpha_pow_beta, log1_arg, log_y, log_alpha, beta_minus_one; the sum of beta_minus_one
      ////  log_y - 2 log(log1_arg); the alpha, beta summand of a column; two_inv_log1_arg, y_pow_beta,
      ////  inv_alpha_pow_beta and the partials; its to_ref intermediates held in the one workspace of the chunks, taken
      ////  once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      constexpr bool alpha_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr bool beta_is_a_column = !stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      workspace_of_a_chunk w_inv_alpha, w_y_div_alpha, w_y_div_alpha_pow_beta, w_log1_arg, w_log_y, w_log_alpha;
      workspace_of_a_chunk w_beta_minus_one, w_two_inv_log1_arg, w_y_pow_beta, w_inv_alpha_pow_beta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y, alpha, beta positive finite)
            every_row_checks = every_row_checks && every_one_of((y_val > 0.0) && (y_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            const auto inv_alpha = w_inv_alpha.hold(1.0 / alpha_val, n);
            const auto y_div_alpha = w_y_div_alpha.hold(y_val * inv_alpha, n);
            const auto y_div_alpha_pow_beta
                = w_y_div_alpha_pow_beta.hold(pow_of_loglogistic_lpdf(y_div_alpha, beta_val), n);
            const auto log1_arg = w_log1_arg.hold(1.0 + y_div_alpha_pow_beta, n);
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            const auto log_alpha = w_log_alpha.hold(log_of(alpha_val), n);
            const auto beta_minus_one = w_beta_minus_one.hold(beta_val - 1.0, n);
            sum_beta_minus_one_log_y_minus_two_log_log1_arg
                += sum_of_the_chunk(beta_minus_one * log_y - 2.0 * log_of(log1_arg), n);
            if constexpr (alpha_beta_summand && (alpha_is_a_column || beta_is_a_column)) {
                  sum_alpha_beta += sum_of_the_chunk(
                      N * (log_of(beta_val) - log_alpha - beta_minus_one * log_alpha) / N_alpha_beta, n);
            }
            if constexpr (y_has_vars || alpha_has_vars || beta_has_vars) {
                  if (y_takes_it_here || alpha_takes_it_here || beta_takes_it_here) {
                        const auto two_inv_log1_arg = w_two_inv_log1_arg.hold(2.0 * (1.0 / log1_arg), n);
                        if constexpr (y_has_vars || alpha_has_vars) {
                              if (y_takes_it_here || alpha_takes_it_here) {
                                    const auto y_pow_beta = w_y_pow_beta.hold(pow_of_loglogistic_lpdf(y_val, beta_val), n);
                                    //// (cut SQ1p: stock's to_ref_if (:113-115), the hold only when y and alpha have vars,
                                    ////  else pow's lazy lambda (no packets: a one-number y's or alpha's sum is sequential).
                                    ////  Before, the hold always, kept)
                                    // const auto inv_alpha_pow_beta
                                    //     = w_inv_alpha_pow_beta.hold(pow_of_loglogistic_lpdf(inv_alpha, beta_val), n);
                                    const auto inv_alpha_pow_beta = [&]() {
                                          if constexpr (y_has_vars && alpha_has_vars) {
                                                return w_inv_alpha_pow_beta.hold(pow_of_loglogistic_lpdf(inv_alpha, beta_val), n);
                                          } else {
                                                return pow_of_loglogistic_lpdf(inv_alpha, beta_val);
                                          }
                                    }();
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, n,
                                                                         beta_minus_one * (1.0 / y_val)
                                                                             - two_inv_log1_arg * (beta_val * inv_alpha_pow_beta)
                                                                                   * y_pow_beta * (1.0 / y_val));
                                    }
                                    if constexpr (alpha_has_vars) {
                                          take_the_partials_of_the_chunk(alpha_o, s, n,
                                                                         -beta_val * inv_alpha
                                                                             - two_inv_log1_arg * y_pow_beta * (-beta_val)
                                                                                   * inv_alpha_pow_beta * inv_alpha);
                                    }
                              }
                        }
                        if constexpr (beta_has_vars) {
                              take_the_partials_of_the_chunk(beta_o, s, n,
                                                             (1.0 * (1.0 / beta_val)) + log_y - log_alpha
                                                                 - two_inv_log1_arg * y_div_alpha_pow_beta
                                                                       * log_of(y_div_alpha));
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y, alpha, beta positive finite)
                  every_row_checks = every_row_checks && std::isfinite(y_i) && y_i > 0 && std::isfinite(alpha_i)
                      && alpha_i > 0 && std::isfinite(beta_i) && beta_i > 0;
                  const double inv_alpha_i = inv(alpha_i);
                  const double y_div_alpha_i = y_i * inv_alpha_i;
                  const double y_div_alpha_pow_beta_i = pow(y_div_alpha_i, beta_i);
                  const double log1_arg_i = 1 + y_div_alpha_pow_beta_i;
                  const double log_y_i = std::log(y_i);
                  const double log_alpha_i = std::log(alpha_i);
                  const double beta_minus_one_i = beta_i - 1.0;
                  //// (Stan: logp = sum(beta_minus_one * log_y - 2.0 * log(log1_arg)))
                  sum_beta_minus_one_log_y_minus_two_log_log1_arg
                      += beta_minus_one_i * log_y_i - 2.0 * std::log(log1_arg_i);
                  //// (Stan: logp += sum(N * (log(beta) - log_alpha - beta_minus_one * log_alpha) / N_alpha_beta))
                  if constexpr (alpha_beta_summand) {
                        if (alpha_o.is_a_column || beta_o.is_a_column) {
                              sum_alpha_beta += N * (std::log(beta_i) - log_alpha_i - beta_minus_one_i * log_alpha_i)
                                  / N_alpha_beta;
                        }
                  }
                  //// (Stan's partials: two_inv_log1_arg = 2.0 * inv(log1_arg); d/dy = beta_minus_one * inv_y
                  ////  - two_inv_log1_arg * (beta * inv_alpha_pow_beta) * y_pow_beta * inv_y; d/dalpha = -beta * inv_alpha
                  ////  - two_inv_log1_arg * y_pow_beta * (-beta) * inv_alpha_pow_beta * inv_alpha; d/dbeta = (1.0 * inv(beta))
                  ////  + log_y - log_alpha - two_inv_log1_arg * y_div_alpha_pow_beta * log(y_div_alpha))
                  if constexpr (y_has_vars || alpha_has_vars || beta_has_vars) {
                        const double two_inv_log1_arg_i = 2.0 * inv(log1_arg_i);
                        if constexpr (y_has_vars || alpha_has_vars) {
                              const double y_pow_beta_i = pow(y_i, beta_i);
                              const double inv_alpha_pow_beta_i = pow(inv_alpha_i, beta_i);
                              if constexpr (y_has_vars) {
                                    const double inv_y_i = inv(y_i);
                                    y_o.take_the_partial(i, beta_minus_one_i * inv_y_i
                                                                - two_inv_log1_arg_i * (beta_i * inv_alpha_pow_beta_i)
                                                                      * y_pow_beta_i * inv_y_i);
                              }
                              if constexpr (alpha_has_vars) {
                                    alpha_o.take_the_partial(i, -beta_i * inv_alpha_i
                                                                    - two_inv_log1_arg_i * y_pow_beta_i * (-beta_i)
                                                                          * inv_alpha_pow_beta_i * inv_alpha_i);
                              }
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i, (1.0 * inv(beta_i)) + log_y_i - log_alpha_i
                                                             - two_inv_log1_arg_i * y_div_alpha_pow_beta_i
                                                                   * std::log(y_div_alpha_i));
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(beta));
      }
      if constexpr (alpha_beta_summand) {
            if (!alpha_o.is_a_column && !beta_o.is_a_column) {
                  const double log_alpha = std::log(alpha_o.number);
                  sum_alpha_beta = N * (std::log(beta_o.number) - log_alpha - (beta_o.number - 1.0) * log_alpha)
                      / N_alpha_beta;
            }
      }
      double logp = sum_beta_minus_one_log_y_minus_two_log_log1_arg;
      if constexpr (alpha_beta_summand) logp += sum_alpha_beta;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of loglogistic_lpdf, as the chunk loop above takes them (prim/prob/loglogistic_lpdf.hpp
            ////  :116-137): two_inv_log1_arg = 2 / (1 + (y / alpha)^beta); (beta - 1) / y - two_inv_log1_arg beta
            ////  alpha^-beta y^beta / y for y, -beta / alpha + two_inv_log1_arg y^beta beta alpha^-beta / alpha for
            ////  alpha, 1 / beta + log y - log alpha - two_inv_log1_arg (y / alpha)^beta log(y / alpha) for beta; the
            ////  operands' values from their own records, nothing captured)
            //// (cut KL1llp: the lines run stock's to_ref sequence (:230-291) into the forward's own pieces, as CF1emn:
            ////  inv_alpha, y_div_alpha, y_div_alpha_pow_beta (Stan's std::pow on each element), log1_arg, beta_minus_one,
            ////  log_y and log_alpha (Eigen's log); two_inv_log1_arg = 2.0 * (1.0 / log1_arg), y_pow_beta and
            ////  inv_alpha_pow_beta stock's lazy expressions; y's line with stock's inv_y = 1.0 / y, beta's with Eigen's
            ////  log(y_div_alpha); y, alpha, beta in that order, each into its own room, a held column copied first into its
            ////  own room. The row loop of std::log before, kept below, no longer reached)
            const auto lines = [piece_of_inv_alpha = w_inv_alpha, piece_of_y_div_alpha = w_y_div_alpha, piece_of_y_div_alpha_pow_beta = w_y_div_alpha_pow_beta, piece_of_log1_arg = w_log1_arg, piece_of_log_y = w_log_y, piece_of_log_alpha = w_log_alpha, piece_of_beta_minus_one = w_beta_minus_one](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!alpha_is_held_here || alpha_room != nullptr)
                                                   && (!beta_is_held_here || beta_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || alpha_room != nullptr || beta_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("loglogistic_lpdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_alpha = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("loglogistic_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val * alpha_val + beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("loglogistic_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_alpha = into_its_piece(piece_of_inv_alpha, 1.0 / alpha_val);
                                    const auto y_div_alpha = into_its_piece(piece_of_y_div_alpha, y_val * inv_alpha);
                                    const auto y_div_alpha_pow_beta = into_its_piece(piece_of_y_div_alpha_pow_beta, pow_of_loglogistic_lpdf(y_div_alpha, beta_val));
                                    const auto log1_arg = into_its_piece(piece_of_log1_arg, 1.0 + y_div_alpha_pow_beta);
                                    const auto two_inv_log1_arg = 2.0 * (1.0 / log1_arg);
                                    //// (cut KL1llp b: log_y and log_alpha held before any room is written, as a held y or
                                    ////  alpha is read from its own room)
                                    const bool beta_takes_its_line = beta_room != nullptr;
                                    //// (stock's to_ref_if, taken at run time as hold_if: written into its piece only when
                                    ////  beta's line is asked; a number stays a number)
                                    const auto into_its_piece_if = [&](const bool take, const workspace_of_a_chunk& piece, const auto& e) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                                return static_cast<double>(e);
                                          } else {
                                                if (take) return into_its_piece(piece, e);
                                                return array_of_a_chunk(piece.place, m);
                                          }
                                    };
                                    const auto log_y = into_its_piece_if(beta_takes_its_line, piece_of_log_y, log_of(y_val));
                                    const auto log_alpha = into_its_piece_if(beta_takes_its_line, piece_of_log_alpha, log_of(alpha_val));
                                    if (y_room != nullptr || alpha_room != nullptr) {
                                          const auto y_pow_beta = pow_of_loglogistic_lpdf(y_val, beta_val);
                                          const auto inv_alpha_pow_beta = pow_of_loglogistic_lpdf(inv_alpha, beta_val);
                                          //// (cut KL1llp c: alpha's line first, as it reads y_pow_beta of y, which a held y has
                                          ////  in its own room until y's line writes it)
                                          if (alpha_room != nullptr) {
                                                partials_of_a_chunk(alpha_room, m) = -beta_val * inv_alpha - two_inv_log1_arg * y_pow_beta * (-beta_val) * inv_alpha_pow_beta * inv_alpha;
                                          }
                                          if (y_room != nullptr) {
                                                const auto beta_minus_one = into_its_piece(piece_of_beta_minus_one, beta_val - 1.0);
                                                partials_of_a_chunk(y_room, m) = beta_minus_one * (1.0 / y_val) - two_inv_log1_arg * (beta_val * inv_alpha_pow_beta) * y_pow_beta * (1.0 / y_val);
                                          }
                                    }
                                    if (beta_takes_its_line) {
                                          partials_of_a_chunk(beta_room, m) = (1.0 * (1.0 / beta_val)) + log_y - log_alpha - two_inv_log1_arg * y_div_alpha_pow_beta * log_of(y_div_alpha);
                                    }
                              }
                        };
                        const auto with_beta = [&](const auto& y_val, const auto& alpha_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, array_of_a_chunk(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, beta_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_beta(y_val, array_of_a_chunk(values_of_alpha, m));
                              } else {
                                    with_beta(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double y_dbl = y_r.value(n);
                        const double alpha_dbl = alpha_r.value(n);
                        const double beta_dbl = beta_r.value(n);
                        const double inv_alpha = 1.0 / alpha_dbl;
                        const double y_div_alpha = y_dbl * inv_alpha;
                        const double y_div_alpha_pow_beta = std::pow(y_div_alpha, beta_dbl);
                        const double two_inv_log1_arg = 2.0 / (1.0 + y_div_alpha_pow_beta);
                        const double y_pow_beta = std::pow(y_dbl, beta_dbl);
                        const double inv_alpha_pow_beta = std::pow(inv_alpha, beta_dbl);
                        if (y_room != nullptr) y_room[n - s] = (beta_dbl - 1.0) / y_dbl - two_inv_log1_arg * (beta_dbl * inv_alpha_pow_beta) * y_pow_beta / y_dbl;
                        if (alpha_room != nullptr) alpha_room[n - s] = -beta_dbl * inv_alpha - two_inv_log1_arg * y_pow_beta * (-beta_dbl) * inv_alpha_pow_beta * inv_alpha;
                        if (beta_room != nullptr) beta_room[n - s] = 1.0 / beta_dbl + std::log(y_dbl) - std::log(alpha_dbl) - two_inv_log1_arg * y_div_alpha_pow_beta * std::log(y_div_alpha);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
