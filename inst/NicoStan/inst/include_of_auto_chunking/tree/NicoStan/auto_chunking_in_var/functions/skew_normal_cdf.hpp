#pragma once
//// skew_normal_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/skew_normal_cdf.hpp, term for term and in its order (diff = (y - mu) /
//// sigma, scaled_diff = diff / sqrt 2, cdf_ = 0.5 erfc(-scaled_diff) - 2 owens_t(diff, alpha), cdf = prod(cdf_), its
//// partials through cdf_quot = cdf / cdf_ and rep_deriv), written into the store of the evaluation made once instead
//// of the containers Stan makes. Each chunk runs Stan's own Eigen expressions on the chunk's view of the operands
//// (values_of_the_chunk), erfc, erf and owens_t Stan's scalar functions on each element as apply_scalar_unary and
//// apply_scalar_binary run them, its to_ref intermediates held in the one workspace of the chunks, taken once and
//// reused for every chunk. Every partial of Stan holds the factor cdf, the product over all the rows: each row's
//// partial is written without it (1 / cdf_ in place of cdf_quot), the product is made up across the chunks, and the
//// factor is applied in the reverse as it reads the partials (no second pass over the store). A chunk with a row out
//// of Stan's bounds is not computed (owens_t may throw its own message there; Stan checks before its maths), and Stan's
//// checks throw Stan's message after the rows. The one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_cdf_by_chunks(const T_y& y,
                                                                            const T_loc& mu,
                                                                            const T_scale& sigma,
                                                                            const T_shape& alpha) {

      static constexpr const char* function = "skew_normal_cdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", sigma, "Shape paramter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, alpha));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      //// (cut CF1s, cdb946f3's CDF-FACTOR class: every column of parameters is of kind 3, its stock line, cdf_quot =
      ////  cdf / cdf_ inside, worked out in the reverse once cdf is known; the operands were of kind 0 before)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
      //// (the row's cdf_ of stock :74-76, kept in the store of the evaluation, R numbers taken once, for the second
      ////  pass and the reverse's lines; none when no operand has parameters)
      double* const cdf_of_the_rows = (stan::is_constant_all<T_y, T_loc, T_scale, T_shape>::value == false)
                                          ? ::nico::auto_chunking::numbers_of_the_evaluation(R)
                                          : nullptr;
      //// (operands 0, 1, 2, 3: y, mu, sigma, alpha)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& alpha_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      double cdf = 1.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_diff, w_scaled_diff, w_cdf_, w_one_over_cdf_, w_diff_square, w_rep_deriv;
      for (long c = 0; c < R; c += rows_of_a_chunk) {
            const long n = std::min(R - c, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, c, n);
            fill_the_rows_of(mu_o, mu, c, n);
            fill_the_rows_of(sigma_o, sigma, c, n);
            fill_the_rows_of(alpha_o, alpha, c, n);
            const auto y_val = values_of_the_chunk(y_o, y, c, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, c, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, c, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, c, n);
            //// (Stan's checks: y not NaN; mu finite; sigma positive; alpha finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(sigma_val > 0.0)
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity));
            if (!every_row_checks) continue;
            //// (Stan's own values, the chunk's rows)
            const auto diff = w_diff.hold((y_val - mu_val) / sigma_val, n);
            const auto scaled_diff = w_scaled_diff.hold(diff / stan::math::SQRT_TWO, n);
            const auto erfc_part = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                        return std::erfc(-static_cast<double>(scaled_diff));
                  } else {
                        return (-scaled_diff).unaryExpr([](const double x) { return std::erfc(x); });
                  }
            }();
            const auto owens_part = [&]() {
                  constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(diff)>>::value;
                  constexpr bool b_sc = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                  if constexpr (a_sc && b_sc) {
                        return stan::math::owens_t(static_cast<double>(diff), static_cast<double>(alpha_val));
                  } else if constexpr (a_sc) {
                        const double a_number = static_cast<double>(diff);
                        return alpha_val.unaryExpr([a_number](const double x) { return stan::math::owens_t(a_number, x); });
                  } else if constexpr (b_sc) {
                        const double b_number = static_cast<double>(alpha_val);
                        return diff.unaryExpr([b_number](const double x) { return stan::math::owens_t(x, b_number); });
                  } else {
                        return diff.binaryExpr(alpha_val, [](const double x, const double z) { return stan::math::owens_t(x, z); });
                  }
            }();
            const auto cdf_ = w_cdf_.hold(0.5 * erfc_part - 2.0 * owens_part, n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(cdf_)>>::value) {
                  cdf *= std::pow(static_cast<double>(cdf_), static_cast<double>(n));
            } else {
                  cdf *= static_cast<double>(cdf_.prod());
            }
            //// (cut CF1s: the chunk's cdf_ into the store, for the second pass and the reverse; no partial here, as cdf
            ////  is not known yet. The partials taken before, kept, never compiled)
            if (cdf_of_the_rows != nullptr) {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(cdf_)>>::value) {
                        for (long i = 0; i < n; i++) cdf_of_the_rows[c + i] = cdf_;
                  } else {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(cdf_of_the_rows + c, n) = cdf_;
                  }
            }
#if 0
            //// (Stan's partials without the factor cdf: cdf_quot / cdf = 1 / cdf_)
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || alpha_has_vars) {
                  const auto one_over_cdf_ = w_one_over_cdf_.hold(1.0 / cdf_, n);
                  const auto diff_square = w_diff_square.hold(square_of(diff), n);
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const auto rep_deriv = w_rep_deriv.hold((erf_of(alpha_val * scaled_diff) + 1.0)
                                                                    * stan::math::INV_SQRT_TWO_PI * one_over_cdf_
                                                                    / sigma_val * exp_of(-0.5 * diff_square),
                                                                n);
                        if constexpr (mu_has_vars) {
                              take_the_partials_of_the_chunk(mu_o, c, n, -rep_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              take_the_partials_of_the_chunk(sigma_o, c, n, -rep_deriv * diff);
                        }
                        if constexpr (y_has_vars) {
                              take_the_partials_of_the_chunk(y_o, c, n, rep_deriv);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        const auto alpha_square = square_of(alpha_val);
                        take_the_partials_of_the_chunk(
                            alpha_o, c, n,
                            -2.0 * exp_of(-0.5 * diff_square * (1.0 + alpha_square))
                                / ((1.0 + alpha_square) * stan::math::TWO_PI) * one_over_cdf_);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1s)
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long c = 0; c < R; c += rows_of_a_chunk) {
      //       const long n = std::min(R - c, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, c, n);
      //       fill_the_rows_of(mu_o, mu, c, n);
      //       fill_the_rows_of(sigma_o, sigma, c, n);
      //       fill_the_rows_of(alpha_o, alpha, c, n);
      //       for (long i = c; i < c + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             const double alpha_i = alpha_o.value(i);
      //             //// (Stan's checks: y not NaN; mu finite; sigma positive; alpha finite)
      //             //// (a row out of bounds is not computed: Stan's checks throw Stan's message after the rows)
      //             const bool row_checks = !std::isnan(y_i) && std::isfinite(mu_i) && sigma_i > 0
      //                 && std::isfinite(alpha_i);
      //             every_row_checks = every_row_checks && row_checks;
      //             if (!row_checks) continue;
      //             //// (Stan's own values, row n)
      //             const double diff = (y_i - mu_i) / sigma_i;
      //             const double scaled_diff = diff / stan::math::SQRT_TWO;
      //             const double cdf_n
      //                 = 0.5 * stan::math::erfc(-scaled_diff) - 2 * stan::math::owens_t(diff, alpha_i);
      //             cdf *= cdf_n;
      //             //// (Stan's partials without the factor cdf: cdf_quot / cdf = 1 / cdf_n)
      //             const double one_over_cdf_n = 1.0 / cdf_n;
      //             const double diff_square = diff * diff;
      //             if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
      //                   const double rep_deriv = (stan::math::erf(alpha_i * scaled_diff) + 1)
      //                                            * stan::math::INV_SQRT_TWO_PI * one_over_cdf_n / sigma_i
      //                                            * std::exp(-0.5 * diff_square);
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, -rep_deriv);
      //                   }
      //                   if constexpr (sigma_has_vars) {
      //                         sigma_o.take_the_partial(i, -rep_deriv * diff);
      //                   }
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, rep_deriv);
      //                   }
      //             }
      //             if constexpr (alpha_has_vars) {
      //                   const double alpha_square = alpha_i * alpha_i;
      //                   const double exp_tmp = std::exp(-0.5 * diff_square * (1.0 + alpha_square));
      //                   alpha_o.take_the_partial(i, -2.0 * exp_tmp / ((1 + alpha_square) * stan::math::TWO_PI)
      //                                                   * one_over_cdf_n);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      //// (the factor cdf of every partial, now that the product over all the rows is made: a column's factor applied
      ////  in the reverse as it reads the partials, a scalar's sum multiplied once)
      //// (cut CF1s: no factor on any partial. A one-number operand with parameters takes stock's lines with cdf_quot =
      ////  cdf / cdf_ inside (:81-83), summed as stock's broadcast does, in a second pass of the chunks on the forward's
      ////  own rooms and the store's cdf_; every column of parameters is of kind 3, its lines in the reverse below. The
      ////  factor put on before, kept)
      // times_every_partial(o, cdf);
      // for (int k = 0; k < 4; k++) {
      //       operand_run_by_chunks& ok = o[k];
      //       if (!ok.has_vars) continue;
      //       if (ok.is_a_column) {
      //             ok.factor_of_the_partials *= cdf;
      //       } else {
      //             ok.partial_of_the_scalar *= cdf;
      //       }
      // }
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool mu_is_one_number = mu_has_vars && !mu_o.is_a_column;
      const bool sigma_is_one_number = sigma_has_vars && !sigma_o.is_a_column;
      const bool alpha_is_one_number = alpha_has_vars && !alpha_o.is_a_column;
      if (y_is_one_number || mu_is_one_number || sigma_is_one_number || alpha_is_one_number) {
            for (long c = 0; c < R; c += rows_of_a_chunk) {
                  const long n = std::min(R - c, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, c, n);
                  fill_the_rows_of(mu_o, mu, c, n);
                  fill_the_rows_of(sigma_o, sigma, c, n);
                  fill_the_rows_of(alpha_o, alpha, c, n);
                  const auto y_val = values_of_the_chunk(y_o, y, c, n);
                  const auto mu_val = values_of_the_chunk(mu_o, mu, c, n);
                  const auto sigma_val = values_of_the_chunk(sigma_o, sigma, c, n);
                  const auto alpha_val = values_of_the_chunk(alpha_o, alpha, c, n);
                  const auto diff = w_diff.hold((y_val - mu_val) / sigma_val, n);
                  const auto scaled_diff = w_scaled_diff.hold(diff / stan::math::SQRT_TWO, n);
                  const auto cdf_quot
                      = w_one_over_cdf_.hold(cdf / Eigen::Map<const Eigen::Array<double, -1, 1>>(cdf_of_the_rows + c, n), n);
                  const auto diff_square = w_diff_square.hold(diff * diff, n);
                  if (y_is_one_number || mu_is_one_number || sigma_is_one_number) {
                        const auto erf_arg = alpha_val * scaled_diff;
                        const auto rep_deriv = [&]() {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(erf_arg)>>::value) {
                                    return w_rep_deriv.hold((std::erf(static_cast<double>(erf_arg)) + 1.0) * stan::math::INV_SQRT_TWO_PI
                                                                * cdf_quot / sigma_val * exp_of(-0.5 * diff_square), n);
                              } else {
                                    return w_rep_deriv.hold((erf_arg.unaryExpr([](const double x) { return std::erf(x); }) + 1.0) * stan::math::INV_SQRT_TWO_PI
                                                                * cdf_quot / sigma_val * exp_of(-0.5 * diff_square), n);
                              }
                        }();
                        if (mu_is_one_number) {
                              mu_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv, n);
                        }
                        if (sigma_is_one_number) {
                              sigma_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv * diff, n);
                        }
                        if (y_is_one_number) {
                              y_o.partial_of_the_scalar += sum_of_the_chunk(rep_deriv, n);
                        }
                  }
                  if (alpha_is_one_number) {
                        const auto alpha_square = alpha_val * alpha_val;
                        alpha_o.partial_of_the_scalar += sum_of_the_chunk(-2.0 * exp_of(-0.5 * diff_square * (1.0 + alpha_square))
                                                                              / ((1.0 + alpha_square) * stan::math::TWO_PI) * cdf_quot,
                                                                          n);
                  }
            }
      }
      if (kind_of_the_partials == 3) {
            //// (cut CF1s: stock's partials of skew_normal_cdf (prim/prob/skew_normal_cdf.hpp :78-110) on the chunk, Eigen
            ////  arrays as stock's: diff = (y - mu) / sigma, scaled_diff = diff / SQRT_TWO, cdf_quot = cdf / cdf_ (cdf_ the
            ////  forward's, from the store), diff_square = square(diff), rep_deriv = (erf(alpha scaled_diff) + 1)
            ////  INV_SQRT_TWO_PI cdf_quot / sigma exp(-0.5 diff_square), mu's -rep_deriv, sigma's -rep_deriv diff, y's
            ////  rep_deriv, alpha's -2 exp(-0.5 diff_square (1 + alpha^2)) / ((1 + alpha^2) TWO_PI) cdf_quot. rep_deriv
            ////  goes once into the first room asked for of y, mu, sigma, the other two take theirs from it, that room its
            ////  own last; a one-number operand is its double; erf is Stan's scalar each. A row loop, the same lines, for
            ////  an operand with no plain values)
            const auto lines = [cdf, cdf_of_the_rows](const operand_run_by_chunks* operands,
                                                      const long s,
                                                      const long m,
                                                      double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& alpha_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const alpha_room = rooms[3];
                  if (m <= 0) return;
                  if (y_r.is_a_column) (void)y_r.value(s);
                  if (mu_r.is_a_column) (void)mu_r.value(s);
                  if (sigma_r.is_a_column) (void)sigma_r.value(s);
                  if (alpha_r.is_a_column) (void)alpha_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!mu_r.is_a_column || mu_r.plain_values != nullptr)
                                                    && (!sigma_r.is_a_column || sigma_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr);
                  double* const room_of_rep_deriv = y_room != nullptr ? y_room : (mu_room != nullptr ? mu_room : sigma_room);
                  if (every_value_is_plain) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> cdf_of_the_chunk(cdf_of_the_rows + s, m);
                        const auto the_lines_of_the_chunk
                            = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& alpha_val) {
                                    const auto diff = (y_val - mu_val) / sigma_val;
                                    const auto scaled_diff = diff / stan::math::SQRT_TWO;
                                    const auto cdf_quot = cdf / cdf_of_the_chunk;
                                    const auto diff_square = diff * diff;
                                    if (room_of_rep_deriv != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>> rep_deriv(room_of_rep_deriv, m);
                                          const auto erf_arg = alpha_val * scaled_diff;
                                          const auto erf_val = [&]() {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(erf_arg)>>::value) {
                                                      return std::erf(static_cast<double>(erf_arg));
                                                } else {
                                                      return erf_arg.unaryExpr([](const double x) { return std::erf(x); });
                                                }
                                          }();
                                          const auto exp_arg = -0.5 * diff_square;
                                          const auto exp_val = [&]() {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(exp_arg)>>::value) {
                                                      return std::exp(static_cast<double>(exp_arg));
                                                } else {
                                                      return exp_arg.exp();
                                                }
                                          }();
                                          rep_deriv = (erf_val + 1.0) * stan::math::INV_SQRT_TWO_PI * cdf_quot / sigma_val * exp_val;
                                          if (mu_room != nullptr && mu_room != room_of_rep_deriv) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -rep_deriv;
                                          }
                                          if (sigma_room != nullptr && sigma_room != room_of_rep_deriv) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = -rep_deriv * diff;
                                          }
                                          if (room_of_rep_deriv == mu_room) {
                                                rep_deriv = -rep_deriv;
                                          } else if (room_of_rep_deriv == sigma_room) {
                                                rep_deriv = -rep_deriv * diff;
                                          }
                                    }
                                    if (alpha_room != nullptr) {
                                          const auto alpha_square = alpha_val * alpha_val;
                                          const auto exp_arg = -0.5 * diff_square * (1.0 + alpha_square);
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(exp_arg)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                    = -2.0 * std::exp(static_cast<double>(exp_arg))
                                                      / ((1.0 + alpha_square) * stan::math::TWO_PI) * cdf_quot;
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                    = -2.0 * exp_arg.exp()
                                                      / ((1.0 + alpha_square) * stan::math::TWO_PI) * cdf_quot;
                                          }
                                    }
                              };
                        const auto with_alpha = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val,
                                                           Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_r.plain_values + s, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, alpha_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    with_alpha(y_val, mu_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(sigma_r.plain_values + s, m));
                              } else {
                                    with_alpha(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(mu_r.plain_values + s, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  for (long i = s; i < s + m; i++) {
                        const double alpha_i = alpha_r.value(i);
                        const double sigma_i = sigma_r.value(i);
                        const double diff = (y_r.value(i) - mu_r.value(i)) / sigma_i;
                        const double scaled_diff = diff / stan::math::SQRT_TWO;
                        const double cdf_quot = cdf / cdf_of_the_rows[i];
                        const double diff_square = diff * diff;
                        if (room_of_rep_deriv != nullptr) {
                              const double rep_deriv = (std::erf(alpha_i * scaled_diff) + 1.0) * stan::math::INV_SQRT_TWO_PI * cdf_quot
                                                       / sigma_i * std::exp(-0.5 * diff_square);
                              if (y_room != nullptr) y_room[i - s] = rep_deriv;
                              if (mu_room != nullptr) mu_room[i - s] = -rep_deriv;
                              if (sigma_room != nullptr) sigma_room[i - s] = -rep_deriv * diff;
                        }
                        //// (cut CF1s b: alpha's line holds no lambda in stock, so its exp is Eigen's packet one: the exponent
                        ////  here, row by row, then the exp over the chunk and the rest of the line below; the row's
                        ////  std::exp before, kept)
                        if (alpha_room != nullptr) {
                              const double alpha_square = alpha_i * alpha_i;
                              // alpha_room[i - s] = -2.0 * std::exp(-0.5 * diff_square * (1.0 + alpha_square))
                              //                     / ((1.0 + alpha_square) * stan::math::TWO_PI) * cdf_quot;
                              alpha_room[i - s] = -0.5 * diff_square * (1.0 + alpha_square);
                        }
                  }
                  if (alpha_room != nullptr && m > 0) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> exp_tmp(alpha_room, m);
                        exp_tmp = exp_tmp.exp();
                        for (long i = s; i < s + m; i++) {
                              const double alpha_i = alpha_r.value(i);
                              const double alpha_square = alpha_i * alpha_i;
                              const double cdf_quot = cdf / cdf_of_the_rows[i];
                              alpha_room[i - s] = -2.0 * alpha_room[i - s] / ((1.0 + alpha_square) * stan::math::TWO_PI) * cdf_quot;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
