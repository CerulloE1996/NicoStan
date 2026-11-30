#pragma once
//// exp_mod_normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/exp_mod_normal_lpdf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen
//// expressions (inv_sigma, sigma_sq, lambda_sigma_sq, mu_minus_y, inner_term, erfc_calc, the summands, deriv_logerfc and
//// the partials) on the chunk's view of the operands (values_of_the_chunk), its to_ref intermediates held in the one
//// workspace of the chunks, taken once and reused for every chunk; a scalar operand is a number in them, its terms one
//// number a chunk, never one a row. The forward runs the value and each row's partials chunk by chunk; the one node's
//// reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lpdf_by_chunks(const T_y& y,
                                                                                    const T_loc& mu,
                                                                                    const T_scale& sigma,
                                                                                    const T_inv_scale& lambda) {

      using stan::math::erfc;
      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::INV_SQRT_TWO;
      using stan::math::LOG_TWO;
      using stan::math::SQRT_TWO_OVER_SQRT_PI;
      using stan::math::square;
      static constexpr const char* function = "exp_mod_normal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Inv_scale paramter", lambda);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, lambda));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && stan::is_constant_all<T_inv_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, sigma, lambda)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(lambda, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& lambda_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool lambda_takes_it_here = lambda_has_vars && !(lambda_o.is_a_column && lambda_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool constant_summand = include_summand<propto>::value;
      constexpr bool lambda_summand = include_summand<propto, T_inv_scale>::value;
      constexpr bool lambda_is_a_column = !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value;
      //// (a scalar sigma: 1 / sigma and sigma^2 once, as Stan's inv(sigma_val) and square(sigma_val) of a scalar)
      // const double inv_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : inv(sigma_o.number);
      // const double sigma_sq_of_a_scalar = sigma_o.is_a_column ? 0.0 : square(sigma_o.number);
      //// (Stan's square and erfc of a number or of a chunk's array: square of an array is Eigen's square (Stan's prim
      ////  square); erfc is Stan's scalar erfc, std::erfc, on each element, as apply_scalar_unary runs it)
      const auto square_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>(e) * static_cast<double>(e);
            } else {
                  return e.square();
            }
      };
      const auto erfc_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::erfc(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return std::erfc(x); });
            }
      };
      double sum_log_lambda = 0.0;
      double sum_of_the_rows = 0.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_sigma_sq, w_lambda_sigma_sq, w_mu_minus_y, w_inner_term, w_erfc_calc,
          w_deriv_logerfc, w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(lambda_o, lambda, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, n);
            //// (Stan's checks: y not NaN; mu finite; sigma positive finite; lambda positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto sigma_sq = w_sigma_sq.hold(square_of(sigma_val), n);
            const auto lambda_sigma_sq = w_lambda_sigma_sq.hold(lambda_val * sigma_sq, n);
            const auto mu_minus_y = w_mu_minus_y.hold(mu_val - y_val, n);
            const auto inner_term = w_inner_term.hold((mu_minus_y + lambda_sigma_sq) * INV_SQRT_TWO * inv_sigma, n);
            const auto erfc_calc = w_erfc_calc.hold(erfc_of(inner_term), n);
            if constexpr (lambda_summand && lambda_is_a_column) {
                  sum_log_lambda += sum_of_the_chunk(log_of(lambda_val), n);
            }
            sum_of_the_rows += sum_of_the_chunk(lambda_val * (mu_minus_y + 0.5 * lambda_sigma_sq) + log_of(erfc_calc), n);
            //// (Stan's partials: deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI exp(-inner^2) / erfc(inner); d/dmu
            ////  = lambda + deriv_logerfc / sigma = -d/dy; d/dsigma = sigma lambda^2 + deriv_logerfc (lambda
            ////  - (mu - y) / sigma^2); d/dlambda = 1 / lambda + lambda sigma^2 + mu - y + deriv_logerfc sigma)
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || lambda_has_vars) {
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || lambda_takes_it_here) {
                        const auto deriv_logerfc
                            = w_deriv_logerfc.hold(-SQRT_TWO_OVER_SQRT_PI * exp_of(-square_of(inner_term)) / erfc_calc, n);
                        if constexpr (y_has_vars || mu_has_vars) {
                              if (y_takes_it_here || mu_takes_it_here) {
                                    const auto deriv = w_deriv.hold(lambda_val + deriv_logerfc * inv_sigma, n);
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, n, -deriv);
                                    }
                                    if constexpr (mu_has_vars) {
                                          take_the_partials_of_the_chunk(mu_o, s, n, deriv);
                                    }
                              }
                        }
                        if constexpr (sigma_has_vars) {
                              take_the_partials_of_the_chunk(
                                  sigma_o, s, n,
                                  sigma_val * square_of(lambda_val) + deriv_logerfc * (lambda_val - mu_minus_y / sigma_sq));
                        }
                        if constexpr (lambda_has_vars) {
                              take_the_partials_of_the_chunk(
                                  lambda_o, s, n, 1.0 / lambda_val + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_val);
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       fill_the_rows_of(lambda_o, lambda, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             const double lambda_i = lambda_o.value(i);
      //             //// (Stan's checks: y not NaN; mu finite; sigma positive finite; lambda positive finite)
      //             every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i)
      //                 && std::isfinite(sigma_i) && sigma_i > 0 && std::isfinite(lambda_i) && lambda_i > 0;
      //             const double inv_sigma_i = sigma_o.is_a_column ? inv(sigma_i) : inv_sigma_of_a_scalar;
      //             const double sigma_sq_i = sigma_o.is_a_column ? square(sigma_i) : sigma_sq_of_a_scalar;
      //             const double lambda_sigma_sq_i = lambda_i * sigma_sq_i;
      //             const double mu_minus_y_i = mu_i - y_i;
      //             const double inner_term_i = (mu_minus_y_i + lambda_sigma_sq_i) * INV_SQRT_TWO * inv_sigma_i;
      //             const double erfc_calc_i = erfc(inner_term_i);
      //             if constexpr (lambda_summand) {
      //                   if (lambda_o.is_a_column) sum_log_lambda += std::log(lambda_i);
      //             }
      //             sum_of_the_rows += lambda_i * (mu_minus_y_i + 0.5 * lambda_sigma_sq_i) + std::log(erfc_calc_i);
      //             const double exp_m_sq_inner_term_i = std::exp(-square(inner_term_i));
      //             const double deriv_logerfc_i = -SQRT_TWO_OVER_SQRT_PI * exp_m_sq_inner_term_i / erfc_calc_i;
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double deriv_i = lambda_i + deriv_logerfc_i * inv_sigma_i;
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, -deriv_i);
      //                   }
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, deriv_i);
      //                   }
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, sigma_i * square(lambda_i)
      //                                                   + deriv_logerfc_i * (lambda_i - mu_minus_y_i / sigma_sq_i));
      //             }
      //             if constexpr (lambda_has_vars) {
      //                   lambda_o.take_the_partial(i, inv(lambda_i) + lambda_sigma_sq_i + mu_minus_y_i
      //                                                    + deriv_logerfc_i * sigma_i);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_positive_finite(function, "Inv_scale parameter", stan::math::value_of(lambda));
      }
      const double N = static_cast<double>(R);
      if constexpr (lambda_summand) {
            if (!lambda_o.is_a_column) sum_log_lambda = std::log(lambda_o.number) * N;
      }
      double logp = 0.0;
      if constexpr (constant_summand) logp -= LOG_TWO * N;
      if constexpr (lambda_summand) {
            // logp += sum_log_lambda;
            //// (cut SN1em: stock's sum(log(lambda)) * N / size(lambda), :81, left to right; a one-number lambda's is
            ////  already its log times N, stock's * N / 1)
            logp += lambda_o.is_a_column ? sum_log_lambda * N / static_cast<double>(stan::math::size(lambda)) : sum_log_lambda;
      }
      logp += sum_of_the_rows;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exp_mod_normal_lpdf, as the chunk loop above takes them (prim/prob/exp_mod_normal_lpdf.hpp
            ////  :92-113): deriv = lambda + deriv_logerfc / sigma, -deriv for y, deriv for mu, sigma lambda^2 + deriv_logerfc
            ////  (lambda - (mu - y) / sigma^2) for sigma, 1 / lambda + lambda sigma^2 + mu - y + deriv_logerfc sigma for
            ////  lambda; the operands' values from their own records, nothing captured)
            //// (cut KL1emnp: the lines run stock's to_ref sequence (:230-283) into the forward's own pieces, as CF1emn:
            ////  inv_sigma, sigma_sq, lambda_sigma_sq, mu_minus_y, inner_term, erfc_calc (Stan's std::erfc on each element);
            ////  deriv_logerfc with Eigen's exp into inner_term's piece (its last read); then y, mu, sigma (stock's sigma
            ////  square(lambda)) and lambda, in that order, each into its own room, a held column copied first into its own
            ////  room and a held sigma kept for lambda's line in erfc_calc's piece (no longer read). The row loop of
            ////  std::exp before, kept below, no longer reached)
            const auto lines = [square_of, erfc_of, piece_of_inv_sigma = w_inv_sigma, piece_of_sigma_sq = w_sigma_sq, piece_of_lambda_sigma_sq = w_lambda_sigma_sq, piece_of_mu_minus_y = w_mu_minus_y, piece_of_inner_term = w_inner_term, piece_of_erfc_calc = w_erfc_calc](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& lambda_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const lambda_room = rooms[3];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  if (lambda_r.is_a_column && m > 0) (void)lambda_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool lambda_is_held_here = lambda_r.is_a_column && lambda_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr)
                                                   && (!lambda_is_held_here || lambda_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr || lambda_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lpdf's lines with a held column and no room for its values", m);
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
                        if (lambda_is_held_here) {
                              for (long i = 0; i < m; i++) lambda_room[i] = lambda_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_lambda = lambda_is_held_here ? lambda_room : lambda_r.plain_values + (lambda_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& lambda_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + lambda_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto sigma_sq = into_its_piece(piece_of_sigma_sq, square_of(sigma_val));
                                    const auto lambda_sigma_sq = into_its_piece(piece_of_lambda_sigma_sq, lambda_val * sigma_sq);
                                    const auto mu_minus_y = into_its_piece(piece_of_mu_minus_y, mu_val - y_val);
                                    const auto inner_term = into_its_piece(piece_of_inner_term, (mu_minus_y + lambda_sigma_sq) * stan::math::INV_SQRT_TWO * inv_sigma);
                                    const auto erfc_calc = into_its_piece(piece_of_erfc_calc, erfc_of(inner_term));
                                    const auto deriv_logerfc = into_its_piece(piece_of_inner_term, -stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-square_of(inner_term)) / erfc_calc);
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = -(lambda_val + deriv_logerfc * inv_sigma);
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = lambda_val + deriv_logerfc * inv_sigma;
                                    }
                                    //// (a held sigma that lambda's line reads after sigma's line writes its room: kept first in
                                    ////  erfc_calc's piece, no longer read)
                                    const bool sigma_is_kept_apart = sigma_is_held_here && sigma_room != nullptr && lambda_room != nullptr;
                                    if constexpr (!std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          if (sigma_is_kept_apart) partials_of_a_chunk(piece_of_erfc_calc.place, m) = sigma_val;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = sigma_val * square_of(lambda_val) + deriv_logerfc * (lambda_val - mu_minus_y / sigma_sq);
                                    }
                                    if (lambda_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                                partials_of_a_chunk(lambda_room, m) = (1.0 / lambda_val) + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_val;
                                          } else {
                                                const array_of_a_chunk sigma_for_lambda(sigma_is_kept_apart ? piece_of_erfc_calc.place : sigma_val.data(), m);
                                                partials_of_a_chunk(lambda_room, m) = (1.0 / lambda_val) + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_for_lambda;
                                          }
                                    }
                              }
                        };
                        const auto with_lambda = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if (lambda_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, array_of_a_chunk(values_of_lambda, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, lambda_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    with_lambda(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    with_lambda(y_val, mu_val, sigma_r.value(s));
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
                  for (long n = s; n < s + 0; n++) {
                        const double sigma_dbl = sigma_r.value(n);
                        const double lambda_dbl = lambda_r.value(n);
                        const double inv_sigma = 1.0 / sigma_dbl;
                        const double sigma_sq = sigma_dbl * sigma_dbl;
                        const double lambda_sigma_sq = lambda_dbl * sigma_sq;
                        const double mu_minus_y = mu_r.value(n) - y_r.value(n);
                        const double inner_term = (mu_minus_y + lambda_sigma_sq) * stan::math::INV_SQRT_TWO * inv_sigma;
                        const double erfc_calc = std::erfc(inner_term);
                        const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-inner_term * inner_term) / erfc_calc;
                        const double deriv = lambda_dbl + deriv_logerfc * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -deriv;
                        if (mu_room != nullptr) mu_room[n - s] = deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = sigma_dbl * lambda_dbl * lambda_dbl + deriv_logerfc * (lambda_dbl - mu_minus_y / sigma_sq);
                        if (lambda_room != nullptr) lambda_room[n - s] = 1.0 / lambda_dbl + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_dbl;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
