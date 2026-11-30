#pragma once
//// normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/normal_lpdf.hpp, term for term and in its order (inv_sigma = 1 / sigma,
//// y_scaled = (y - mu) * inv_sigma, scaled_diff = inv_sigma * y_scaled; the partials -scaled_diff, scaled_diff and
//// inv_sigma * y_scaled^2 - inv_sigma), written into the store of the evaluation made once instead of the containers
//// Stan makes. The forward runs the value and each row's partials chunk by chunk (the calculator's chunk length); the
//// one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lpdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma) {

      using stan::math::include_summand;
      static constexpr const char* function = "normal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>();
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
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      double sum_y_scaled_sq = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, cdb946f3's design: one column of vars, kind 3, read from the block at stride 1, on the block's own main
      ////  tape and in no open loop chunk: its partials go into the block's gradient in the forward, chunk by chunk, its
      ////  rows zeroed where first written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse
      ////  adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of normal_lpdf on each chunk, term for term: inv_sigma = inv(sigma), y_scaled = (y -
      ////  mu) inv_sigma, y_scaled_sq = y_scaled y_scaled, the sums of y_scaled_sq and log(sigma), scaled_diff =
      ////  inv_sigma y_scaled and the partials -scaled_diff, inv_sigma y_scaled_sq - inv_sigma, scaled_diff; its to_ref
      ////  intermediates held in the one workspace of the chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_scaled, w_y_scaled_sq, w_scaled_diff;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y not NaN, mu finite, sigma positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(sigma_val > 0.0);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_scaled = w_y_scaled.hold((y_val - mu_val) * inv_sigma, n);
            //// (cut NP2: held only when sigma has vars, as Stan's to_ref_if of sigma's vars (prim/prob/normal_lpdf.hpp
            ////  :77-78); otherwise the lazy product, read by the sum alone)
            const auto y_scaled_sq = w_y_scaled_sq.hold_if<sigma_has_vars>(y_scaled * y_scaled, n);
            sum_y_scaled_sq += sum_of_the_chunk(y_scaled_sq, n);
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, from the arrays held above)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: assigned when the rows are wholly fresh in the record, else added, the operand's one copy)
                  if (&c == &mu_o) {
                        c.add_the_partials_of_the_rows(s, n, inv_sigma * y_scaled);
                  } else if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, -(inv_sigma * y_scaled));
                  } else {
                        c.add_the_partials_of_the_rows(s, n, inv_sigma * y_scaled_sq - inv_sigma);
                  }
            }
            if constexpr (sigma_summand) {
                  if (sigma_o.is_a_column) sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                  const auto scaled_diff = w_scaled_diff.hold(inv_sigma * y_scaled, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -scaled_diff);
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, inv_sigma * y_scaled_sq - inv_sigma);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, scaled_diff);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: y not NaN, mu finite, sigma positive)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i) && sigma_i > 0;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_scaled = (y_i - mu_i) * inv_sigma;
                  const double y_scaled_sq = y_scaled * y_scaled;
                  sum_y_scaled_sq += y_scaled_sq;
                  if constexpr (sigma_summand) {
                        if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_i);
                  }
                  const double scaled_diff = inv_sigma * y_scaled;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -scaled_diff);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, inv_sigma * y_scaled_sq - inv_sigma);
                  }
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, scaled_diff);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      //// (Stan's log density, its terms in its order: -0.5 sum(y_scaled^2), N times the constant, and
      ////  sum(log(sigma)) * N / size(sigma), N times the one log when sigma is a scalar)
      const double N = static_cast<double>(R);
      double logp = -0.5 * sum_y_scaled_sq;
      if constexpr (include_summand<propto>::value) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * N;
      }
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number);
            logp -= sum_log_sigma * N / static_cast<double>(stan::math::size(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of normal_lpdf, as the chunk loop above takes them: scaled_diff = inv_sigma y_scaled with
            ////  y_scaled = (y - mu) inv_sigma: -scaled_diff for y, scaled_diff for mu, inv_sigma y_scaled^2 - inv_sigma for
            ////  sigma (prim/prob/normal_lpdf.hpp :76-101); the operands' values read from their own records in the store,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut NP1: each operand once a chunk, its one number or an Eigen Map of its plain values + s (AA1's
                  ////  place, set by its first value(s)); then Stan's own partials of the chunk as Eigen array expressions
                  ////  into the rooms, in stock's order: inv_sigma = inv(sigma), one double when sigma is one number;
                  ////  y_scaled = (y - mu) inv_sigma; scaled_diff = inv_sigma y_scaled (prim/prob/normal_lpdf.hpp :76-101).
                  ////  A column with no plain values, or y and mu both single numbers, keeps the row loop below)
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
                              view_of(mu_r, [&](const auto& mu_v) {
                                    view_of(sigma_r, [&](const auto& sigma_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value)) {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                      //// (sigma one number: inv_sigma once, a double)
                                                      const double inv_sigma = 1.0 / sigma_v;
                                                      const auto y_scaled = (y_v - mu_v) * inv_sigma;
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(inv_sigma * y_scaled);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = inv_sigma * y_scaled;
                                                      if (sigma_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * y_scaled * y_scaled - inv_sigma;
                                                      }
                                                } else {
                                                      //// (sigma a column: inv_sigma the column's inverse, element by element)
                                                      const auto inv_sigma = sigma_v.inverse();
                                                      const auto y_scaled = (y_v - mu_v) * inv_sigma;
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(inv_sigma * y_scaled);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = inv_sigma * y_scaled;
                                                      if (sigma_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * y_scaled * y_scaled - inv_sigma;
                                                      }
                                                }
                                                the_chunk_is_done = true;
                                          }
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double y_scaled = (y_r.value(n) - mu_r.value(n)) * inv_sigma;
                        const double scaled_diff = inv_sigma * y_scaled;
                        if (y_room != nullptr) y_room[n - s] = -scaled_diff;
                        if (mu_room != nullptr) mu_room[n - s] = scaled_diff;
                        if (sigma_room != nullptr) sigma_room[n - s] = inv_sigma * y_scaled * y_scaled - inv_sigma;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
