#pragma once
//// lognormal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/lognormal_lpdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lognormal_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> lognormal_lpdf_by_chunks(const T_y& y,
                                                                  const T_loc& mu,
                                                                  const T_scale& sigma) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::square;
      static constexpr const char* function = "lognormal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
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
      //// (operands 0, 1, 2: y, mu, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool y_summand = include_summand<propto, T_y>::value;
      double sum_square_logy_m_mu_inv_sigma_sq = 0.0;
      double sum_log_sigma = 0.0;
      double sum_log_y = 0.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars, kind 3, read from the block at stride 1, on the block's
      ////  own main tape and in no open loop chunk: its partials go into the block's gradient in the forward, chunk by
      ////  chunk, its rows zeroed where first written as every writer's are, then added; its multiple 1, so at adjoint 1
      ////  the reverse adds nothing and reads nothing. rows_added_in_the_forward: the rows added, taken back out when a y
      ////  of 0 makes the density LOG_ZERO, whose partials are all 0)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      long rows_added_in_the_forward = 0;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of lognormal_lpdf on each chunk, term for term: inv_sigma = inv(sigma_val),
      ////  inv_sigma_sq = square(inv_sigma), log_y = log(y_val), logy_m_mu = log_y - mu_val; the sums of
      ////  square(logy_m_mu) inv_sigma_sq, log(sigma) (a column sigma) and log_y (a column y); logy_m_mu_div_sigma =
      ////  logy_m_mu inv_sigma_sq and the partials -(1 + logy_m_mu_div_sigma) / y_val, logy_m_mu_div_sigma,
      ////  (logy_m_mu_div_sigma logy_m_mu - 1) inv_sigma; its to_ref intermediates held in the one workspace of the
      ////  chunks, taken once and reused for every chunk; a summand of scalars only is worked out once after the chunks)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      constexpr bool y_is_a_column = !stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      workspace_of_a_chunk w_inv_sigma, w_inv_sigma_sq, w_log_y, w_logy_m_mu, w_logy_m_mu_div_sigma;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y nonnegative; mu finite; sigma positive finite; then any y == 0 gives LOG_ZERO)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            a_y_is_zero = a_y_is_zero || any_one_of(y_val == 0.0);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto inv_sigma_sq = w_inv_sigma_sq.hold(inv_sigma * inv_sigma, n);
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            const auto logy_m_mu = w_logy_m_mu.hold(log_y - mu_val, n);
            sum_square_logy_m_mu_inv_sigma_sq += sum_of_the_chunk(logy_m_mu * logy_m_mu * inv_sigma_sq, n);
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, from the arrays held above,
            ////  in Stan's order: logy_m_mu_div_sigma = logy_m_mu inv_sigma_sq; -(1 + it) / y for y, it for mu, (it
            ////  logy_m_mu - 1) inv_sigma for sigma; none from the chunk of the first y of 0 on)
            if (column_added_in_the_forward != nullptr && !a_y_is_zero) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &mu_o) {
                        c.add_the_partials_of_the_rows(s, n, logy_m_mu * inv_sigma_sq);
                  } else if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, -((1.0 + logy_m_mu * inv_sigma_sq) / y_val));
                  } else {
                        c.add_the_partials_of_the_rows(s, n, (logy_m_mu * inv_sigma_sq * logy_m_mu - 1.0) * inv_sigma);
                  }
                  rows_added_in_the_forward = s + n;
            }
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if constexpr (y_summand && y_is_a_column) {
                  sum_log_y += sum_of_the_chunk(log_y, n);
            }
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                  const auto logy_m_mu_div_sigma = w_logy_m_mu_div_sigma.hold(logy_m_mu * inv_sigma_sq, n);
                  //// (cut IL1j: stock's int 1s (:94, :100), so a one-number y's or sigma's sum has stock's flags)
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -(1 + logy_m_mu_div_sigma) / y_val);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, logy_m_mu_div_sigma);
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n,
                                                       (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: y nonnegative; mu finite; sigma positive finite; then any y == 0 gives LOG_ZERO)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(mu_i) && std::isfinite(sigma_i)
                      && sigma_i > 0;
                  a_y_is_zero = a_y_is_zero || y_i == 0;
                  const double inv_sigma_i = inv(sigma_i);
                  const double inv_sigma_sq_i = square(inv_sigma_i);
                  const double log_y_i = std::log(y_i);
                  const double logy_m_mu_i = log_y_i - mu_i;
                  //// (Stan: logp = N * NEG_LOG_SQRT_TWO_PI - 0.5 * sum(square(logy_m_mu) * inv_sigma_sq))
                  sum_square_logy_m_mu_inv_sigma_sq += square(logy_m_mu_i) * inv_sigma_sq_i;
                  if constexpr (sigma_summand) {
                        if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_i);
                  }
                  if constexpr (y_summand) {
                        if (y_o.is_a_column) sum_log_y += log_y_i;
                  }
                  //// (Stan's partials: logy_m_mu_div_sigma = logy_m_mu * inv_sigma_sq; d/dy = -(1 + logy_m_mu_div_sigma)
                  ////  / y; d/dmu = logy_m_mu_div_sigma; d/dsigma = (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma)
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const double logy_m_mu_div_sigma_i = logy_m_mu_i * inv_sigma_sq_i;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -(1 + logy_m_mu_div_sigma_i) / y_i);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, logy_m_mu_div_sigma_i);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(i, (logy_m_mu_div_sigma_i * logy_m_mu_i - 1) * inv_sigma_i);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_zero) {
            //// (cut FWP1: Stan's partials at LOG_ZERO are all 0, so the rows the forward added are taken back out, chunk
            ////  by chunk, the same values worked out again in the same workspace and subtracted: rows first written by
            ////  this forward go back to 0; rows another writer had added into may differ from before in the last bit,
            ////  harmless, as a LOG_ZERO proposal is rejected)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  for (long s = 0; s < rows_added_in_the_forward; s += rows_of_a_chunk) {
                        const long n = std::min(rows_added_in_the_forward - s, rows_of_a_chunk);
                        fill_the_rows_of(y_o, y, s, n);
                        fill_the_rows_of(mu_o, mu, s, n);
                        fill_the_rows_of(sigma_o, sigma, s, n);
                        const auto y_val = values_of_the_chunk(y_o, y, s, n);
                        const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
                        const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
                        const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
                        const auto inv_sigma_sq = w_inv_sigma_sq.hold(inv_sigma * inv_sigma, n);
                        const auto log_y = w_log_y.hold(log_of(y_val), n);
                        const auto logy_m_mu = w_logy_m_mu.hold(log_y - mu_val, n);
                        Eigen::Map<Eigen::Array<double, -1, 1>> gradient_of_the_chunk(c.block_gradient + s, n);
                        if (&c == &mu_o) {
                              gradient_of_the_chunk -= logy_m_mu * inv_sigma_sq;
                        } else if (&c == &y_o) {
                              gradient_of_the_chunk += (1.0 + logy_m_mu * inv_sigma_sq) / y_val;
                        } else {
                              gradient_of_the_chunk -= (logy_m_mu * inv_sigma_sq * logy_m_mu - 1.0) * inv_sigma;
                        }
                  }
            }
            return stan::math::var(stan::math::LOG_ZERO);
      }
      const double N = static_cast<double>(R);
      //// (cut SN1l, cdb946f3's 18:2x: stock's sum(term) * N / size, left to right (:75-80); a column arm's carried sum
      ////  takes its * N / size here, a one-number arm is stock's one term * N / 1)
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * N;
            if (sigma_o.is_a_column) sum_log_sigma = sum_log_sigma * N / static_cast<double>(stan::math::size(sigma));
      }
      if constexpr (y_summand) {
            if (!y_o.is_a_column) sum_log_y = std::log(y_o.number) * N;
            if (y_o.is_a_column) sum_log_y = sum_log_y * N / static_cast<double>(stan::math::size(y));
      }
      double logp = N * stan::math::NEG_LOG_SQRT_TWO_PI - 0.5 * sum_square_logy_m_mu_inv_sigma_sq;
      if constexpr (sigma_summand) logp -= sum_log_sigma;
      if constexpr (y_summand) logp -= sum_log_y;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of lognormal_lpdf, as the chunk loop above takes them: -(1 + logy_m_mu_div_sigma) / y
            ////  for y, logy_m_mu_div_sigma for mu, (logy_m_mu_div_sigma logy_m_mu - 1) inv_sigma for sigma, with
            ////  logy_m_mu_div_sigma = (log y - mu) / sigma^2 shared (prim/prob/lognormal_lpdf.hpp :70-92); the operands'
            ////  values read from their own records in the store, nothing captured)
            //// (cut KL1lnp: the lines run stock's to_ref sequence into the forward's own pieces, as KL1lnl: inv_sigma,
            ////  inv_sigma_sq = square(inv_sigma), log_y (Eigen's log), logy_m_mu; logy_m_mu_div_sigma = logy_m_mu
            ////  inv_sigma_sq stock's lazy expression; then y, mu and sigma, each into its own room, a held column copied
            ////  first into its own room. The LN1 path and the row loop after it, kept, no longer reached for a room asked)
            const auto lines = [piece_of_inv_sigma = w_inv_sigma, piece_of_inv_sigma_sq = w_inv_sigma_sq, piece_of_log_y = w_log_y, piece_of_logy_m_mu = w_logy_m_mu](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("lognormal_lpdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) sigma_room[i] = sigma_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("lognormal_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((y_val - mu_val) / sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("lognormal_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto inv_sigma_sq = into_its_piece(piece_of_inv_sigma_sq, inv_sigma * inv_sigma);
                                    const auto log_y = into_its_piece(piece_of_log_y, log_of(y_val));
                                    const auto logy_m_mu = into_its_piece(piece_of_logy_m_mu, log_y - mu_val);
                                    const auto logy_m_mu_div_sigma = logy_m_mu * inv_sigma_sq;
                                    if (y_room != nullptr) partials_of_a_chunk(y_room, m) = -(1.0 + logy_m_mu_div_sigma) / y_val;
                                    if (mu_room != nullptr) partials_of_a_chunk(mu_room, m) = logy_m_mu_div_sigma;
                                    if (sigma_room != nullptr) partials_of_a_chunk(sigma_room, m) = (logy_m_mu_div_sigma * logy_m_mu - 1.0) * inv_sigma;
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, array_of_a_chunk(values_of_mu, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut EX4f: a scalar y's log once, as stock's log_y sized to y, prim/prob/lognormal_lpdf.hpp :68-69)
                  const double log_y_of_a_scalar = !y_r.is_a_column ? std::log(y_r.value(s)) : 0.0;
                  //// (cut LN1: a column y's log of the chunk is Stan's own log_y = log(y_val), Eigen's array log of the
                  ////  chunk's values, as the forward (log_of, :87) and stock's body take it, written into the first room
                  ////  asked for; each row reads it back before its own partials are written over it. A y with no plain
                  ////  values (a function of an operand) keeps the row's std::log below)
                  double* const room_of_log_y = y_room != nullptr ? y_room : (mu_room != nullptr ? mu_room : sigma_room);
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  const bool log_y_of_the_chunk_at_once
                      = y_r.is_a_column && m > 0 && room_of_log_y != nullptr && y_r.plain_values != nullptr;
                  if (log_y_of_the_chunk_at_once) {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_y, m)
                            = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m).log();
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double y_dbl = y_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        // const double logy_m_mu = std::log(y_dbl) - mu_r.value(n);
                        // const double logy_m_mu = (y_r.is_a_column ? std::log(y_dbl) : log_y_of_a_scalar) - mu_r.value(n);
                        const double log_y = log_y_of_the_chunk_at_once ? room_of_log_y[n - s]
                                             : (y_r.is_a_column ? std::log(y_dbl) : log_y_of_a_scalar);
                        const double logy_m_mu = log_y - mu_r.value(n);
                        const double logy_m_mu_div_sigma = logy_m_mu * inv_sigma * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -(1.0 + logy_m_mu_div_sigma) / y_dbl;
                        if (mu_room != nullptr) mu_room[n - s] = logy_m_mu_div_sigma;
                        if (sigma_room != nullptr) sigma_room[n - s] = (logy_m_mu_div_sigma * logy_m_mu - 1.0) * inv_sigma;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
