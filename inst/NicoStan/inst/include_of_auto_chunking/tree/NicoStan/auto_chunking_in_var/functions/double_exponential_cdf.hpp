#pragma once
//// double_exponential_cdf, chunk by chunk (the cdf design: two passes over the chunks, as dirichlet_lpdf; his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/double_exponential_cdf.hpp
//// (its stock body), row for row and in its order, instead of the whole arrays Stan makes. Pass 1, chunk by chunk:
//// Stan's checks and the product cdf of each row's (y < mu ? exp(scaled_diff) * 0.5 : 1 - 0.5 / exp(scaled_diff));
//// pass 2, chunk by chunk: each row's rep_deriv (y < mu ? cdf * inv_sigma : cdf * inv_sigma / (2 exp(scaled_diff) - 1),
//// Stan's, which needs cdf first) into the store of the evaluation made once: d/dy = rep_deriv, d/dmu = -rep_deriv,
//// d/dsigma = -rep_deriv * scaled_diff; an operand of size 1 takes the sum of its rows, as Stan's broadcast. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/double_exponential_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> double_exponential_cdf_by_chunks(const T_y& y,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma) {

      using stan::math::inv;
      using std::exp;
      static constexpr const char* function = "double_exponential_cdf";
      //// (Stan's body reads its operands as arrays of one length; the rows read here need the same)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale Parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > 0 ? 3 : 0;
      //// (cut CF1de, as CF1w: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse
      ////  once cdf is known; the test before was columns_of_vars > columns_of_numbers && R sizeof(double) >
      ////  rows_of_a_chunk bytes_of_a_row ? 3 : 0)
      (void)columns_of_numbers;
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
      //// (cut CF1de: no partial in the forward, as cdf is not known yet; the one-number operands after the chunks, every
      ////  column in the reverse. The test before, kept)
      // const bool an_operand_takes_it_here = y_takes_it_here || mu_takes_it_here || sigma_takes_it_here;
      (void)y_takes_it_here;
      (void)mu_takes_it_here;
      (void)sigma_takes_it_here;
      const bool an_operand_takes_it_here = false;
      //// (pass 1, chunk by chunk: Stan's checks and the product cdf)
      double cdf = 1.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of double_exponential_cdf on each chunk, term for term, in one pass: inv_sigma =
      ////  inv(sigma), scaled_diff = (y - mu) inv_sigma, exp_scaled_diff = exp(scaled_diff), the product cdf of
      ////  select(y < mu, exp_scaled_diff 0.5, 1 - 0.5 / exp_scaled_diff), and rep_deriv without its factor cdf
      ////  (select(y < mu, inv_sigma, inv_sigma / (2 exp_scaled_diff - 1))), the factor cdf of every partial put on
      ////  in the reverse; its to_ref intermediates held in the one workspace of the chunks, taken once and reused for
      ////  every chunk. When y and mu are both scalars Stan's select is its one test, as Stan's else branch)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      constexpr bool y_or_mu_is_a_column
          = !stan::is_stan_scalar<std::decay_t<T_y>>::value || !stan::is_stan_scalar<std::decay_t<T_loc>>::value;
      const auto product_of_the_chunk = [](const auto& e) -> double {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return e;
            } else {
                  return e.prod();
            }
      };
      workspace_of_a_chunk w_inv_sigma, w_scaled_diff, w_exp_scaled_diff, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y not NaN; mu finite; sigma positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto scaled_diff = w_scaled_diff.hold((y_val - mu_val) * inv_sigma, m);
            const auto exp_scaled_diff = w_exp_scaled_diff.hold(exp_of(scaled_diff), m);
            if constexpr (y_or_mu_is_a_column) {
                  const auto y_below_mu = (y_val < mu_val);
                  cdf *= product_of_the_chunk(y_below_mu.select(exp_scaled_diff * 0.5, 1.0 - 0.5 / exp_scaled_diff));
                  if (an_operand_takes_it_here) {
                        const auto rep_deriv = w_rep_deriv.hold(y_below_mu.select(inv_sigma, inv_sigma / (2.0 * exp_scaled_diff - 1.0)),
                                                                m);
                        if constexpr (y_has_vars) take_the_partials_of_the_chunk(y_o, s, m, rep_deriv);
                        if constexpr (mu_has_vars) take_the_partials_of_the_chunk(mu_o, s, m, -rep_deriv);
                        if constexpr (sigma_has_vars) take_the_partials_of_the_chunk(sigma_o, s, m, -rep_deriv * scaled_diff);
                  }
            } else {
                  if (y_val < mu_val) {
                        cdf *= product_of_the_chunk(exp_scaled_diff * 0.5);
                        if (an_operand_takes_it_here) {
                              const auto rep_deriv = inv_sigma;
                              if constexpr (y_has_vars) take_the_partials_of_the_chunk(y_o, s, m, rep_deriv);
                              if constexpr (mu_has_vars) take_the_partials_of_the_chunk(mu_o, s, m, -rep_deriv);
                              if constexpr (sigma_has_vars) {
                                    take_the_partials_of_the_chunk(sigma_o, s, m, -rep_deriv * scaled_diff);
                              }
                        }
                  } else {
                        cdf *= product_of_the_chunk(1.0 - 0.5 / exp_scaled_diff);
                        if (an_operand_takes_it_here) {
                              const auto rep_deriv = w_rep_deriv.hold(inv_sigma / (2.0 * exp_scaled_diff - 1.0), m);
                              if constexpr (y_has_vars) take_the_partials_of_the_chunk(y_o, s, m, rep_deriv);
                              if constexpr (mu_has_vars) take_the_partials_of_the_chunk(mu_o, s, m, -rep_deriv);
                              if constexpr (sigma_has_vars) {
                                    take_the_partials_of_the_chunk(sigma_o, s, m, -rep_deriv * scaled_diff);
                              }
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      //// (the factor cdf of every partial, Stan's rep_deriv = cdf ..., applied in the reverse: no second pass)
      //// (cut CF1de, as CF1w: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside, rep_deriv = select(y < mu, cdf inv_sigma, cdf inv_sigma / (2 exp_scaled_diff - 1)), summed as stock's
      ////  broadcast does, in a second pass of the chunks on the forward's own pieces, in the forward's own select or
      ////  branch; every column of vars is of kind 3, its line in the reverse below. The factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool mu_is_one_number = mu_has_vars && !mu_o.is_a_column;
      const bool sigma_is_one_number = sigma_has_vars && !sigma_o.is_a_column;
      if (y_is_one_number || mu_is_one_number || sigma_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, m);
                  fill_the_rows_of(mu_o, mu, s, m);
                  fill_the_rows_of(sigma_o, sigma, s, m);
                  const auto y_val = values_of_the_chunk(y_o, y, s, m);
                  const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
                  const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
                  const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
                  const auto scaled_diff = w_scaled_diff.hold((y_val - mu_val) * inv_sigma, m);
                  const auto exp_scaled_diff = w_exp_scaled_diff.hold(exp_of(scaled_diff), m);
                  const auto take_the_sums = [&](const auto& rep_deriv) {
                        if (y_is_one_number) y_o.partial_of_the_scalar += sum_of_the_chunk(rep_deriv, m);
                        if (mu_is_one_number) mu_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv, m);
                        if (sigma_is_one_number) sigma_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv * scaled_diff, m);
                  };
                  if constexpr (y_or_mu_is_a_column) {
                        const auto y_below_mu = (y_val < mu_val);
                        take_the_sums(w_rep_deriv.hold(y_below_mu.select(cdf * inv_sigma, cdf * inv_sigma / (2.0 * exp_scaled_diff - 1.0)), m));
                  } else {
                        if (y_val < mu_val) {
                              take_the_sums(w_rep_deriv.hold(cdf * inv_sigma, m));
                        } else {
                              take_the_sums(w_rep_deriv.hold(cdf * inv_sigma / (2.0 * exp_scaled_diff - 1.0), m));
                        }
                  }
            }
      }
      //// (the two passes of one element at a time this body replaces, kept; neither runs)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double mu_dbl = mu_o.value(n);
                  const double sigma_dbl = sigma_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  const double inv_sigma = inv(sigma_dbl);
                  const double scaled_diff = (y_dbl - mu_dbl) * inv_sigma;
                  const double exp_scaled_diff = exp(scaled_diff);
                  cdf *= (y_dbl < mu_dbl) ? exp_scaled_diff * 0.5 : 1.0 - 0.5 / exp_scaled_diff;
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      //// (pass 2, chunk by chunk: Stan's rep_deriv of each row and the partials)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long n = s; n < e; n++) {
                  const double y_dbl = y_o.value(n);
                  const double mu_dbl = mu_o.value(n);
                  const double sigma_dbl = sigma_o.value(n);
                  const double inv_sigma = inv(sigma_dbl);
                  const double scaled_diff = (y_dbl - mu_dbl) * inv_sigma;
                  const double exp_scaled_diff = exp(scaled_diff);
                  const double rep_deriv
                      = (y_dbl < mu_dbl) ? cdf * inv_sigma : cdf * inv_sigma / (2 * exp_scaled_diff - 1);
                  if constexpr (y_has_vars) y_o.take_the_partial(n, rep_deriv);
                  if constexpr (mu_has_vars) mu_o.take_the_partial(n, -rep_deriv);
                  if constexpr (sigma_has_vars) sigma_o.take_the_partial(n, -rep_deriv * scaled_diff);
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of double_exponential_cdf without their factor cdf, which times_every_partial above puts
            ////  on, as the chunk loop above takes them: rep_deriv for y, -rep_deriv for mu, -rep_deriv scaled_diff for
            ////  sigma, with inv_sigma = 1 / sigma, scaled_diff = (y - mu) inv_sigma and rep_deriv = inv_sigma when y < mu,
            ////  else inv_sigma / (2 exp(scaled_diff) - 1) (prim/prob/double_exponential_cdf.hpp :71-113); the operands'
            ////  values from their own records, nothing captured)
            //// (cut CF1de: the lines keep cdf, one number, and take stock's rep_deriv with cdf first (:96-102))
            const auto lines = [cdf, room_of_inv_sigma = w_inv_sigma.place, room_of_scaled_diff = w_scaled_diff.place,
                                room_of_exp_scaled_diff = w_exp_scaled_diff.place](const operand_run_by_chunks* operands,
                                                                                  const long s,
                                                                                  const long m,
                                                                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut KL1de: stock's to_ref sequence (prim/prob/double_exponential_cdf.hpp :71-113), each one assignment of
                  ////  its own: inv_sigma, scaled_diff, exp_scaled_diff (Eigen's packet exp) into the forward's own pieces,
                  ////  rep_deriv = select(y < mu, cdf inv_sigma, cdf inv_sigma / (2 exp_scaled_diff - 1)) into y's partial
                  ////  room (else mu's, else sigma's), then mu's -rep_deriv and sigma's -rep_deriv scaled_diff. The test stays
                  ////  on y and mu, as stock's. A held column is copied first: y into y's room, mu into mu's, sigma into
                  ////  inv_sigma's piece. The row loop of std::exp before, gone)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  double* const room_of_rep_deriv = (y_room != nullptr) ? y_room : ((mu_room != nullptr) ? mu_room : sigma_room);
                  const bool the_rooms_are_there = room_of_scaled_diff != nullptr && room_of_exp_scaled_diff != nullptr
                                                   && (!sigma_r.is_a_column || room_of_inv_sigma != nullptr)
                                                   && (!y_is_held_here || y_room != nullptr)
                                                   && (!mu_is_held_here || mu_room != nullptr);
                  if (m > 0 && the_rooms_are_there && room_of_rep_deriv != nullptr) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_inv_sigma[i] = sigma_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma
                            = sigma_is_held_here ? room_of_inv_sigma : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              const auto inv_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          return 1.0 / static_cast<double>(sigma_val);
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_inv_sigma, m) = 1.0 / sigma_val;
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_inv_sigma, m);
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((y_val - mu_val) * inv_sigma)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("double_exponential_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(room_of_scaled_diff, m);
                                    scaled_diff = (y_val - mu_val) * inv_sigma;
                                    Eigen::Map<Eigen::Array<double, -1, 1>> exp_scaled_diff(room_of_exp_scaled_diff, m);
                                    exp_scaled_diff = scaled_diff.exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>> rep_deriv(room_of_rep_deriv, m);
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val < mu_val)>>::value) {
                                          if (y_val < mu_val) {
                                                rep_deriv = cdf * inv_sigma;
                                          } else {
                                                rep_deriv = cdf * inv_sigma / (2.0 * exp_scaled_diff - 1.0);
                                          }
                                    } else {
                                          rep_deriv = (y_val < mu_val).select(cdf * inv_sigma, cdf * inv_sigma / (2.0 * exp_scaled_diff - 1.0));
                                    }
                                    if (room_of_rep_deriv == y_room) {
                                          if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -rep_deriv;
                                          if (sigma_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = -rep_deriv * scaled_diff;
                                    } else if (room_of_rep_deriv == mu_room) {
                                          if (sigma_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = -rep_deriv * scaled_diff;
                                          rep_deriv = -rep_deriv;
                                    } else {
                                          rep_deriv = -rep_deriv * scaled_diff;
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_sigma, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_mu, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0 && room_of_rep_deriv != nullptr) {
                        ::nico::auto_chunking::never_run_unchunked("double_exponential_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
