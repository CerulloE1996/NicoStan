#pragma once
//// double_exponential_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/double_exponential_lpdf.hpp, term for term and in its order,
//// written into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own
//// Eigen expressions (inv_sigma, y_m_mu, fabs, scaled_diff, sign, rep_deriv and the partials) on the chunk's view of
//// the operands (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken once and
//// reused for every chunk; a scalar operand is a number in them, its terms one number a chunk, never one a row. The
//// forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> double_exponential_lpdf_by_chunks(const T_y& y,
                                                                           const T_loc& mu,
                                                                           const T_scale& sigma) {

      using stan::math::fabs;
      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::LOG_TWO;
      using stan::math::sign;
      static constexpr const char* function = "double_exponential_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Shape parameter",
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
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool constant_summand = include_summand<propto>::value;
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (a scalar sigma: 1 / sigma once, as Stan's inv(sigma_val) of a scalar)
      // const double inv_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : inv(sigma_o.number);
      //// (Stan's fabs and sign of a number or of a chunk's array: fabs of an array is Eigen's abs (Stan's prim fabs);
      ////  sign is Stan's scalar sign on each element, as apply_scalar_unary runs it, (z == 0) ? 0 : z < 0 ? -1 : 1)
      const auto fabs_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::fabs(static_cast<double>(e));
            } else {
                  return e.abs();
            }
      };
      //// (cut SQ1g: a number's sign an int, as Stan's sign (prim/fun/sign.hpp :12), so int x double keeps stock's flags)
      const auto sign_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  // return static_cast<double>((e == 0) ? 0 : e < 0 ? -1 : 1);
                  return static_cast<int>((e == 0) ? 0 : e < 0 ? -1 : 1);
            } else {
                  return e.unaryExpr([](const double z) { return static_cast<double>((z == 0) ? 0 : z < 0 ? -1 : 1); });
            }
      };
      double sum_log_sigma = 0.0;
      double sum_scaled_diff = 0.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_m_mu, w_scaled_diff, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y finite; mu finite; sigma positive finite (between the bounds, so not nan))
            every_row_checks = every_row_checks && every_one_of((y_val > -infinity) && (y_val < infinity))
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_m_mu = w_y_m_mu.hold(y_val - mu_val, n);
            const auto scaled_diff = w_scaled_diff.hold(fabs_of(y_m_mu) * inv_sigma, n);
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            sum_scaled_diff += sum_of_the_chunk(scaled_diff, n);
            //// (Stan's partials: d/dy = -sign(y - mu) / sigma, d/dmu = sign(y - mu) / sigma; d/dsigma
            ////  = (|y - mu| / sigma - 1) / sigma)
            //// (cut SQ1g: stock holds rep_deriv only when y and mu both have vars (:91-93), a plain array; else it is the
            ////  lazy sign(y - mu) * inv_sigma, int with doubles, no packets, so a one-number operand's sum of it
            ////  (broadcast_array :31-33) is sequential: stock's lazy expression then, through add_the_sum_of_the_chunk)
            if (y_takes_it_here || mu_takes_it_here) {
                  if constexpr (y_has_vars && mu_has_vars) {
                        const auto rep_deriv = w_rep_deriv.hold(sign_of(y_m_mu) * inv_sigma, n);
                        take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv);
                        take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                  } else if constexpr (y_has_vars) {
                        const auto rep_deriv = sign_of(y_m_mu) * inv_sigma;
                        if (y_o.is_a_column) {
                              take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv);
                        } else {
                              add_the_sum_of_the_chunk(y_o.partial_of_the_scalar, -rep_deriv, n);
                        }
                  } else if constexpr (mu_has_vars) {
                        const auto rep_deriv = sign_of(y_m_mu) * inv_sigma;
                        if (mu_o.is_a_column) {
                              take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                        } else {
                              add_the_sum_of_the_chunk(mu_o.partial_of_the_scalar, rep_deriv, n);
                        }
                  }
            }
            if constexpr (sigma_has_vars) {
                  take_the_partials_of_the_chunk(sigma_o, s, n, inv_sigma * (scaled_diff - 1.0));
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             //// (Stan's checks: y finite; mu finite; sigma positive finite)
      //             every_row_checks = every_row_checks && std::isfinite(y_i) && std::isfinite(mu_i)
      //                 && std::isfinite(sigma_i) && sigma_i > 0;
      //             const double inv_sigma_i = sigma_o.is_a_column ? inv(sigma_i) : inv_sigma_of_a_scalar;
      //             const double y_m_mu_i = y_i - mu_i;
      //             const double scaled_diff_i = fabs(y_m_mu_i) * inv_sigma_i;
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_i);
      //             }
      //             sum_scaled_diff += scaled_diff_i;
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double rep_deriv_i = sign(y_m_mu_i) * inv_sigma_i;
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, -rep_deriv_i);
      //                   }
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, rep_deriv_i);
      //                   }
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, inv_sigma_i * (scaled_diff_i - 1));
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const double N = static_cast<double>(R);
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * N;
      }
      double logp = 0.0;
      if constexpr (constant_summand) logp -= N * LOG_TWO;
      if constexpr (sigma_summand) {
            // logp -= sum_log_sigma;
            //// (cut SN1d: stock's sum(log(sigma)) * N / size(sigma), :85, left to right; a one-number sigma's is already
            ////  its log times N, stock's * N / 1)
            logp -= sigma_o.is_a_column ? sum_log_sigma * N / static_cast<double>(stan::math::size(sigma)) : sum_log_sigma;
      }
      logp -= sum_scaled_diff;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of double_exponential_lpdf, as the chunk loop above takes them: -rep_deriv for y,
            ////  rep_deriv for mu, inv_sigma (|y - mu| inv_sigma - 1) for sigma, with inv_sigma = 1 / sigma and rep_deriv =
            ////  sign(y - mu) inv_sigma (prim/prob/double_exponential_lpdf.hpp :73-102); the operands' values from their
            ////  own records, nothing captured)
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
                  //// (cut EX5d, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/double_exponential_lpdf.hpp :73-105) into the rooms: Stan's sign
                  ////  coefficient-wise, abs, the inverse and products. A column with no plain values keeps the loop below)
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  const auto sign_of = [](const auto& e) {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                              return e == 0 ? 0.0 : (e < 0 ? -1.0 : 1.0);
                        } else {
                              return e.unaryExpr([](const double x) { return x == 0 ? 0.0 : (x < 0 ? -1.0 : 1.0); });
                        }
                  };
                  if (m > 0) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(mu_r, [&](const auto& mu_v) {
                                    view_of(sigma_r, [&](const auto& sigma_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value)) {
                                                const auto y_m_mu = y_v - mu_v;
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                      const double inv_sigma = 1.0 / sigma_v;
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(sign_of(y_m_mu) * inv_sigma);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = sign_of(y_m_mu) * inv_sigma;
                                                } else {
                                                      const auto inv_sigma = sigma_v.inverse();
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(sign_of(y_m_mu) * inv_sigma);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = sign_of(y_m_mu) * inv_sigma;
                                                      if (sigma_room != nullptr) {
                                                            if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * (std::fabs(y_m_mu) * inv_sigma - 1.0);
                                                            } else {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * (y_m_mu.abs() * inv_sigma - 1.0);
                                                            }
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
                        const double y_m_mu = y_r.value(n) - mu_r.value(n);
                        const double sign_of_y_m_mu = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                        const double rep_deriv = sign_of_y_m_mu * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = rep_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = inv_sigma * (std::fabs(y_m_mu) * inv_sigma - 1.0);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
