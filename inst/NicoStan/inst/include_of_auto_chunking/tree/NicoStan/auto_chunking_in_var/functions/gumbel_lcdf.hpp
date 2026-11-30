#pragma once
//// gumbel_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gumbel_lcdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions
//// (scaled_diff = (mu - y) / beta, exp_scaled_diff, rep_deriv and the partials) on the chunk's view of the operands
//// (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken once and reused for
//// every chunk. The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gumbel_lcdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> gumbel_lcdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& beta) {

      static constexpr const char* function = "gumbel_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, mu, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, mu, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's value, -sum(exp(scaled_diff)), scaled_diff = (mu - y) / beta, and partials with rep_deriv =
      ////  exp(scaled_diff) / beta: d/dy = rep_deriv, d/dmu = -rep_deriv, d/dbeta = rep_deriv scaled_diff)
      double sum_exp_scaled_diff = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : beta_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_scaled_diff, w_exp_scaled_diff, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y not nan, mu finite, beta positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(beta_val > 0.0);
            const auto scaled_diff = w_scaled_diff.hold((mu_val - y_val) / beta_val, n);
            const auto exp_scaled_diff = w_exp_scaled_diff.hold(exp_of(scaled_diff), n);
            sum_exp_scaled_diff += sum_of_the_chunk(exp_scaled_diff, n);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here || beta_takes_it_here) {
                  const auto rep_deriv = w_rep_deriv.hold(exp_scaled_diff / beta_val, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, rep_deriv);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, -rep_deriv);
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, n, rep_deriv * scaled_diff);
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's rep_deriv for
            ////  y, -rep_deriv for mu and rep_deriv scaled_diff for beta, rep_deriv = exp(scaled_diff) / beta)
            if (column_added_in_the_forward != nullptr) {
                  const auto rep_deriv = w_rep_deriv.hold(exp_scaled_diff / beta_val, n);
                  if (column_added_in_the_forward == &y_o) {
                        y_o.add_the_partials_of_the_rows(s, n, rep_deriv);
                  } else if (column_added_in_the_forward == &mu_o) {
                        mu_o.add_the_partials_of_the_rows(s, n, -rep_deriv);
                  } else {
                        beta_o.add_the_partials_of_the_rows(s, n, rep_deriv * scaled_diff);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(beta_o, beta, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double beta_i = beta_o.value(i);
      //             //// (Stan's checks: y not nan, mu finite, beta positive)
      //             every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i) && beta_i > 0;
      //             const double scaled_diff = (mu_i - y_i) / beta_i;
      //             const double exp_scaled_diff = stan::math::exp(scaled_diff);
      //             sum_exp_scaled_diff += exp_scaled_diff;
      //             const double rep_deriv = exp_scaled_diff / beta_i;
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(i, rep_deriv);
      //             }
      //             if constexpr (mu_has_vars) {
      //                   mu_o.take_the_partial(i, -rep_deriv);
      //             }
      //             if constexpr (beta_has_vars) {
      //                   beta_o.take_the_partial(i, rep_deriv * scaled_diff);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(beta));
      }
      const double cdf_log = -sum_exp_scaled_diff;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of gumbel_lcdf, as the chunk loop above takes them (prim/prob/gumbel_lcdf.hpp :70-85):
            ////  scaled_diff = (mu - y) / beta, rep_deriv = exp(scaled_diff) / beta: rep_deriv for y, -rep_deriv for mu,
            ////  rep_deriv scaled_diff for beta; the operands' values from their own records, nothing captured)
            //// (cut KL1glcd: the lines run stock's to_ref sequence into the forward's own pieces, as KL1glc: scaled_diff and
            ////  exp_scaled_diff (Eigen's exp); rep_deriv into exp_scaled_diff's piece (its last read); then y, mu and beta,
            ////  each into its own room, every operand read before any room is written. The row loop of std::exp before,
            ////  kept below, no longer reached)
            const auto lines = [piece_of_scaled_diff = w_scaled_diff, piece_of_exp_scaled_diff = w_exp_scaled_diff](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const beta_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!beta_is_held_here || beta_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || beta_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("gumbel_lcdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("gumbel_lcdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((mu_val - y_val) / beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("gumbel_lcdf's lines with every operand a number", m);
                              } else {
                                    const auto scaled_diff = into_its_piece(piece_of_scaled_diff, (mu_val - y_val) / beta_val);
                                    const auto exp_scaled_diff = into_its_piece(piece_of_exp_scaled_diff, exp_of(scaled_diff));
                                    const auto rep_deriv = into_its_piece(piece_of_exp_scaled_diff, exp_scaled_diff / beta_val);
                                    if (y_room != nullptr) partials_of_a_chunk(y_room, m) = rep_deriv;
                                    if (mu_room != nullptr) partials_of_a_chunk(mu_room, m) = -rep_deriv;
                                    if (beta_room != nullptr) partials_of_a_chunk(beta_room, m) = rep_deriv * scaled_diff;
                              }
                        };
                        const auto with_beta = [&](const auto& y_val, const auto& mu_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, array_of_a_chunk(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, beta_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_beta(y_val, array_of_a_chunk(values_of_mu, m));
                              } else {
                                    with_beta(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double beta_val = beta_r.value(n);
                        const double scaled_diff = (mu_r.value(n) - y_r.value(n)) / beta_val;
                        const double rep_deriv = std::exp(scaled_diff) / beta_val;
                        if (y_room != nullptr) y_room[n - s] = rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = -rep_deriv;
                        if (beta_room != nullptr) beta_room[n - s] = rep_deriv * scaled_diff;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
