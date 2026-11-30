#pragma once
//// cauchy_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/cauchy_lpdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions
//// (inv_sigma, y_minus_mu, log1p(square(y_minus_mu inv_sigma)), sigma_squared, y_minus_mu_squared, mu_deriv and the
//// partials) on the chunk's view of the operands (values_of_the_chunk), its to_ref intermediates held in the one
//// workspace of the chunks, taken once and reused for every chunk; a scalar operand is a number in them, its terms one
//// number a chunk, never one a row. Stan's summands are kept apart and added in Stan's order. The forward runs the value
//// and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> cauchy_lpdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::log;
      using stan::math::log1p;
      using stan::math::square;
      static constexpr const char* function = "cauchy_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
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
      if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
            return 0.0;
      }
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (Stan's arrays of a scalar sigma: one number each, made once when sigma passes Stan's check)
      const bool sigma_is_a_number = !sigma_o.is_a_column;
      const double sigma0 = sigma_o.number;
      // const bool sigma0_checks = std::isfinite(sigma0) && sigma0 > 0;
      // const double inv_sigma_once = (sigma_is_a_number && sigma0_checks) ? inv(sigma0) : 0.0;
      // const double sigma_squared_once = (sigma_is_a_number && sigma0_checks) ? square(sigma0) : 0.0;
      //// (Stan's square of a number or of a chunk's array, Eigen's own square for an array as Stan's prim square)
      const auto square_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>(e) * static_cast<double>(e);
            } else {
                  return e.square();
            }
      };
      //// (Stan's summands, each kept apart and added in Stan's order at the end)
      double sum_log1p = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_minus_mu, w_sigma_squared, w_y_minus_mu_squared, w_mu_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y not nan; mu finite; sigma positive finite (between the bounds, so not nan))
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto y_minus_mu = w_y_minus_mu.hold(y_val - mu_val, m);
            //// (cut SQ1: stock's sum(log1p(square(...))) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // sum_log1p += sum_of_the_chunk(log1p_of(square_of(y_minus_mu * inv_sigma)), m);
            add_the_sum_of_the_chunk(sum_log1p, log1p_of(square_of(y_minus_mu * inv_sigma)), m);
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), m);
            }
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                  const auto sigma_squared = w_sigma_squared.hold(square_of(sigma_val), m);
                  const auto y_minus_mu_squared = w_y_minus_mu_squared.hold(square_of(y_minus_mu), m);
                  //// (cut SQ1g: stock holds mu_deriv only when y and mu both have vars (:93-95), a plain array; else it is
                  ////  the lazy 2 * y_minus_mu / (...), int 2 with doubles, which has no packets, so a one-number operand's
                  ////  sum of it (broadcast_array :31-33) is sequential: stock's own lazy expression then, its sum through
                  ////  add_the_sum_of_the_chunk, which follows the expression's own flags)
                  if constexpr (y_has_vars && mu_has_vars) {
                        const auto mu_deriv
                            = w_mu_deriv.hold(2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared), m);
                        take_the_partials_of_the_chunk(y_o, s, m, -mu_deriv);
                        take_the_partials_of_the_chunk(mu_o, s, m, mu_deriv);
                  } else if constexpr (y_has_vars || mu_has_vars) {
                        const auto mu_deriv = 2 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
                        operand_run_by_chunks& the_operand = y_has_vars ? y_o : mu_o;
                        if (the_operand.is_a_column) {
                              if constexpr (y_has_vars) {
                                    take_the_partials_of_the_chunk(y_o, s, m, -mu_deriv);
                              } else {
                                    take_the_partials_of_the_chunk(mu_o, s, m, mu_deriv);
                              }
                        } else {
                              if constexpr (y_has_vars) {
                                    add_the_sum_of_the_chunk(y_o.partial_of_the_scalar, -mu_deriv, m);
                              } else {
                                    add_the_sum_of_the_chunk(mu_o.partial_of_the_scalar, mu_deriv, m);
                              }
                        }
                  }
                  if constexpr (sigma_has_vars) {
                        take_the_partials_of_the_chunk(
                            sigma_o, s, m,
                            (y_minus_mu_squared - sigma_squared) * inv_sigma / (sigma_squared + y_minus_mu_squared));
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long m = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, m);
      //       fill_the_rows_of(mu_o, mu, s, m);
      //       fill_the_rows_of(sigma_o, sigma, s, m);
      //       for (long i = s; i < s + m; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             //// (Stan's checks: y not nan; mu finite; sigma positive finite; a row out of bounds takes no maths)
      //             if (!(!std::isnan(y_i) && std::isfinite(mu_i) && std::isfinite(sigma_i) && sigma_i > 0)) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             const double inv_sigma = sigma_is_a_number ? inv_sigma_once : inv(sigma_i);
      //             const double y_minus_mu = y_i - mu_i;
      //             sum_log1p += log1p(square(y_minus_mu * inv_sigma));
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += log(sigma_i);
      //             }
      //             const double sigma_squared = sigma_is_a_number ? sigma_squared_once : square(sigma_i);
      //             const double y_minus_mu_squared = square(y_minus_mu);
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double mu_deriv = 2 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
      //                   if constexpr (y_has_vars) y_o.take_the_partial(i, -mu_deriv);
      //                   if constexpr (mu_has_vars) mu_o.take_the_partial(i, mu_deriv);
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i,
      //                                            (y_minus_mu_squared - sigma_squared) * inv_sigma
      //                                                / (sigma_squared + y_minus_mu_squared));
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const size_t N = static_cast<size_t>(R);
      double logp = 0.0;
      logp -= sum_log1p;
      if constexpr (include_summand<propto>::value) {
            logp -= N * stan::math::LOG_PI;
      }
      if constexpr (sigma_summand) {
            if (sigma_is_a_number) sum_log_sigma = std::log(sigma0);
            logp -= sum_log_sigma * N / (sigma_is_a_number ? size_t(1) : N);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of cauchy_lpdf, as the chunk loop above takes them, worked out once an element for every
            ////  column asked for: -mu_deriv for y, mu_deriv for mu, (y_minus_mu_squared - sigma_squared) inv_sigma /
            ////  (sigma_squared + y_minus_mu_squared) for sigma, with mu_deriv = 2 y_minus_mu / (sigma_squared +
            ////  y_minus_mu_squared) shared (prim/prob/cauchy_lpdf.hpp :95-110); the operands' values read from their own
            ////  records in the store, nothing captured)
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
                  //// (cut EX5c, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/cauchy_lpdf.hpp :85-115) into the rooms, all arithmetic. A column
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
                              view_of(mu_r, [&](const auto& mu_v) {
                                    view_of(sigma_r, [&](const auto& sigma_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value)) {
                                                const auto y_minus_mu = y_v - mu_v;
                                                const auto sigma_squared = sigma_v * sigma_v;
                                                const auto y_minus_mu_squared = y_minus_mu * y_minus_mu;
                                                if (y_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m)
                                                          = -(2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared));
                                                }
                                                if (mu_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m)
                                                          = 2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
                                                }
                                                if (sigma_room != nullptr) {
                                                      if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                            (void)sigma_squared;
                                                      } else {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m)
                                                                = (y_minus_mu_squared - sigma_squared) * sigma_v.inverse()
                                                                  / (sigma_squared + y_minus_mu_squared);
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
                        const double sigma_dbl = sigma_r.value(n);
                        const double inv_sigma = 1.0 / sigma_dbl;
                        const double y_minus_mu = y_r.value(n) - mu_r.value(n);
                        const double sigma_squared = sigma_dbl * sigma_dbl;
                        const double y_minus_mu_squared = y_minus_mu * y_minus_mu;
                        const double mu_deriv = 2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
                        if (y_room != nullptr) y_room[n - s] = -mu_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = mu_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = (y_minus_mu_squared - sigma_squared) * inv_sigma / (sigma_squared + y_minus_mu_squared);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
