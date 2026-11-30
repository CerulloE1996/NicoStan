#pragma once
//// exp_mod_normal_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/exp_mod_normal_lcdf.hpp (its stock body), row for row and in its
//// order, written into the store of the evaluation made once instead of the whole arrays Stan makes. The forward runs
//// the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk
//// by chunk; an operand of size 1 takes the sum of its rows, as Stan's broadcast. Stan's return at the first infinite
//// y (-infinity for a y below 0, else 0, gradient 0) is kept. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exp_mod_normal_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lcdf_by_chunks(const T_y& y,
                                                                                    const T_loc& mu,
                                                                                    const T_scale& sigma,
                                                                                    const T_inv_scale& lambda) {

      using stan::math::erf;
      using stan::math::exp;
      using stan::math::inv;
      using stan::math::INV_SQRT_TWO;
      using stan::math::INV_SQRT_TWO_PI;
      using stan::math::log;
      using stan::math::SQRT_TWO;
      using stan::math::square;
      static constexpr const char* function = "exp_mod_normal_lcdf";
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
      double cdf_log = 0.0;
      bool every_row_checks = true;
      bool a_y_is_infinite = false;
      double value_of_the_first_infinite_y = 0.0;
      //// (Stan's own Eigen body of exp_mod_normal_lcdf on each chunk, term for term: inv_sigma, diff, v, scaled_diff,
      ////  scaled_diff_diff, erf_calc, exp_term, cdf_n, the sum of log(cdf_n), exp_term_2, deriv_1, deriv_2, deriv_3,
      ////  deriv and the partials; its to_ref intermediates held in the one workspace of the chunks, taken once and
      ////  reused for every chunk. Stan's erf is its scalar erf on each element, as apply_scalar_unary runs it; Stan's
      ////  square of an array is Eigen's square. A chunk after a failed check or an infinite y takes no maths, as Stan
      ////  returns or throws before its maths)
      const auto erf_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::erf(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::erf(x); });
            }
      };
      const auto square_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::square(static_cast<double>(e));
            } else {
                  return e.square();
            }
      };
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_diff, w_v, w_scaled_diff, w_scaled_diff_diff, w_erf_calc, w_exp_term, w_cdf_n,
          w_exp_term_2, w_deriv_1, w_deriv_2, w_deriv_3, w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            fill_the_rows_of(lambda_o, lambda, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, m);
            //// (Stan's checks: y not NaN; mu finite; sigma and lambda positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity));
            //// (Stan's first loop: the first infinite y returns -infinity for a y below 0, else 0)
            if (!a_y_is_infinite && any_one_of((y_val == infinity) || (y_val == -infinity))) {
                  a_y_is_infinite = true;
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_y>>::value) {
                        value_of_the_first_infinite_y = y_val < 0 ? stan::math::negative_infinity() : 0;
                  } else {
                        for (long i = 0; i < m; i++) {
                              if (std::isinf(y_val[i])) {
                                    value_of_the_first_infinite_y = y_val[i] < 0 ? stan::math::negative_infinity() : 0;
                                    break;
                              }
                        }
                  }
            }
            if (!every_row_checks || a_y_is_infinite) continue;
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto diff = w_diff.hold(y_val - mu_val, m);
            const auto v = w_v.hold(lambda_val * sigma_val, m);
            const auto scaled_diff = w_scaled_diff.hold(diff * INV_SQRT_TWO * inv_sigma, m);
            const auto scaled_diff_diff = w_scaled_diff_diff.hold(scaled_diff - v * INV_SQRT_TWO, m);
            const auto erf_calc = w_erf_calc.hold(0.5 * (1.0 + erf_of(scaled_diff_diff)), m);
            const auto exp_term = w_exp_term.hold(exp_of(0.5 * square_of(v) - lambda_val * diff), m);
            const auto cdf_n = w_cdf_n.hold(0.5 + 0.5 * erf_of(scaled_diff) - exp_term * erf_calc, m);
            cdf_log += sum_of_the_chunk(log_of(cdf_n), m);
            //// (cut KL1emnl: under kind 3 stock's deriv_1 is held, so the lines have its room)
            if (kind_of_the_partials == 3) {
                  (void)w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
            }
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || lambda_has_vars) {
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || lambda_takes_it_here) {
                        const auto exp_term_2 = w_exp_term_2.hold(exp_of(-square_of(scaled_diff_diff)), m);
                        if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                              if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                                    const auto deriv_1 = w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
                                    const auto deriv_2 = w_deriv_2.hold(INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma, m);
                                    const auto deriv_3
                                        = w_deriv_3.hold(INV_SQRT_TWO_PI * exp_of(-square_of(scaled_diff)) * inv_sigma, m);
                                    if constexpr (y_has_vars || mu_has_vars) {
                                          if (y_takes_it_here || mu_takes_it_here) {
                                                const auto deriv = w_deriv.hold((deriv_1 - deriv_2 + deriv_3) / cdf_n, m);
                                                if constexpr (y_has_vars) take_the_partials_of_the_chunk(y_o, s, m, deriv);
                                                if constexpr (mu_has_vars) take_the_partials_of_the_chunk(mu_o, s, m, -deriv);
                                          }
                                    }
                                    if constexpr (sigma_has_vars) {
                                          take_the_partials_of_the_chunk(sigma_o, s, m,
                                                                         -((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO) / cdf_n);
                                    }
                              }
                        }
                        if constexpr (lambda_has_vars) {
                              take_the_partials_of_the_chunk(lambda_o, s, m,
                                                             exp_term * (INV_SQRT_TWO_PI * sigma_val * exp_term_2 - (v * sigma_val - diff) * erf_calc) / cdf_n);
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            fill_the_rows_of(lambda_o, lambda, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double mu_val = mu_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  const double lambda_val = lambda_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma and lambda positive finite. Stan's first loop: the
                  ////  first infinite y returns -infinity for a y below 0, else 0)
                  every_row_checks = every_row_checks && !std::isnan(y_val) && std::isfinite(mu_val)
                      && std::isfinite(sigma_val) && sigma_val > 0 && std::isfinite(lambda_val) && lambda_val > 0;
                  if (!a_y_is_infinite && std::isinf(y_val)) {
                        a_y_is_infinite = true;
                        value_of_the_first_infinite_y = y_val < 0 ? stan::math::negative_infinity() : 0;
                  }
                  if (!(every_row_checks && !a_y_is_infinite)) continue;
                  const double inv_sigma = inv(sigma_val);
                  const double diff = y_val - mu_val;
                  const double v = lambda_val * sigma_val;
                  const double scaled_diff = diff * INV_SQRT_TWO * inv_sigma;
                  const double scaled_diff_diff = scaled_diff - v * INV_SQRT_TWO;
                  const double erf_calc = 0.5 * (1 + erf(scaled_diff_diff));
                  const double exp_term = exp(0.5 * square(v) - lambda_val * diff);
                  const double cdf_n = 0.5 + 0.5 * erf(scaled_diff) - exp_term * erf_calc;
                  cdf_log += log(cdf_n);
                  const double exp_term_2 = exp(-square(scaled_diff_diff));
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const double deriv_1 = lambda_val * exp_term * erf_calc;
                        const double deriv_2 = INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                        const double sq_scaled_diff = square(scaled_diff);
                        const double exp_m_sq_scaled_diff = exp(-sq_scaled_diff);
                        const double deriv_3 = INV_SQRT_TWO_PI * exp_m_sq_scaled_diff * inv_sigma;
                        if constexpr (y_has_vars || mu_has_vars) {
                              const double deriv = (deriv_1 - deriv_2 + deriv_3) / cdf_n;
                              if constexpr (y_has_vars) y_o.take_the_partial(n, deriv);
                              if constexpr (mu_has_vars) mu_o.take_the_partial(n, -deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(
                                  n,
                                  -((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO) / cdf_n);
                        }
                  }
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(n,
                                                  exp_term
                                                      * (INV_SQRT_TWO_PI * sigma_val * exp_term_2
                                                         - (v * sigma_val - diff) * erf_calc)
                                                      / cdf_n);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_positive_finite(function, "Inv_scale parameter", stan::math::value_of(lambda));
      }
      if (a_y_is_infinite) {
            //// (Stan's explicit return for an infinite y, its gradient 0)
            return stan::math::var(value_of_the_first_infinite_y);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exp_mod_normal_lcdf, as the chunk loop above takes them (prim/prob/exp_mod_normal_lcdf.hpp
            ////  :73-131): deriv = (deriv_1 - deriv_2 + deriv_3) / cdf_n for y, -deriv for mu, -((deriv_1 - deriv_2) v
            ////  + (deriv_3 - deriv_2) scaled_diff sqrt 2) / cdf_n for sigma, exp_term (sigma exp_term_2 / sqrt(2 pi)
            ////  - (v sigma - diff) erf_calc) / cdf_n for lambda; the operands' values from their own records, nothing
            ////  captured)
            //// (cut KL1emnl: the lines run stock's to_ref sequence into the forward's own pieces, as CF1emn without the
            ////  cdf factor: inv_sigma, diff, v, scaled_diff, scaled_diff_diff, erf_calc (std::erf on each element), exp_term
            ////  (stock's 0.5 square(v), Eigen's exp), cdf_n, deriv_1; exp_term_2 into scaled_diff_diff's piece (its last
            ////  read); deriv_2 and deriv_3 stock's lazy expressions; then y, mu, lambda and sigma, in that order, each into
            ////  its own room, a held column copied first into its own room. The row loop of std::exp before, kept below,
            ////  no longer reached)
            const auto lines = [erf_of, square_of, piece_of_inv_sigma = w_inv_sigma, piece_of_diff = w_diff, piece_of_v = w_v, piece_of_scaled_diff = w_scaled_diff, piece_of_scaled_diff_diff = w_scaled_diff_diff, piece_of_erf_calc = w_erf_calc, piece_of_exp_term = w_exp_term, piece_of_cdf_n = w_cdf_n, piece_of_deriv_1 = w_deriv_1](const operand_run_by_chunks* operands,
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
                        ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lcdf's lines with a held column and no room for its values", m);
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
                                          ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lcdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& lambda_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + lambda_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lcdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto diff = into_its_piece(piece_of_diff, y_val - mu_val);
                                    const auto v = into_its_piece(piece_of_v, lambda_val * sigma_val);
                                    const auto scaled_diff = into_its_piece(piece_of_scaled_diff, diff * stan::math::INV_SQRT_TWO * inv_sigma);
                                    const auto scaled_diff_diff = into_its_piece(piece_of_scaled_diff_diff, scaled_diff - v * stan::math::INV_SQRT_TWO);
                                    const auto erf_calc = into_its_piece(piece_of_erf_calc, 0.5 * (1.0 + erf_of(scaled_diff_diff)));
                                    const auto exp_term = into_its_piece(piece_of_exp_term, exp_of(0.5 * square_of(v) - lambda_val * diff));
                                    const auto cdf_n = into_its_piece(piece_of_cdf_n, 0.5 + 0.5 * erf_of(scaled_diff) - exp_term * erf_calc);
                                    const auto deriv_1 = into_its_piece(piece_of_deriv_1, lambda_val * exp_term * erf_calc);
                                    const auto exp_term_2 = into_its_piece(piece_of_scaled_diff_diff, exp_of(-square_of(scaled_diff_diff)));
                                    const auto deriv_2 = stan::math::INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                                    const auto deriv_3 = stan::math::INV_SQRT_TWO_PI * exp_of(-square_of(scaled_diff)) * inv_sigma;
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = (deriv_1 - deriv_2 + deriv_3) / cdf_n;
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = -((deriv_1 - deriv_2 + deriv_3) / cdf_n);
                                    }
                                    if (lambda_room != nullptr) {
                                          partials_of_a_chunk(lambda_room, m) = exp_term * (stan::math::INV_SQRT_TWO_PI * sigma_val * exp_term_2 - (v * sigma_val - diff) * erf_calc) / cdf_n;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = -((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * stan::math::SQRT_TWO) / cdf_n;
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
                        const double diff = y_r.value(n) - mu_r.value(n);
                        const double v = lambda_dbl * sigma_dbl;
                        const double scaled_diff = diff * stan::math::INV_SQRT_TWO * inv_sigma;
                        const double scaled_diff_diff = scaled_diff - v * stan::math::INV_SQRT_TWO;
                        const double erf_calc = 0.5 * (1.0 + std::erf(scaled_diff_diff));
                        const double exp_term = std::exp(0.5 * v * v - lambda_dbl * diff);
                        const double cdf_n = 0.5 + 0.5 * std::erf(scaled_diff) - exp_term * erf_calc;
                        const double exp_term_2 = std::exp(-scaled_diff_diff * scaled_diff_diff);
                        const double deriv_1 = lambda_dbl * exp_term * erf_calc;
                        const double deriv_2 = stan::math::INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                        const double deriv_3 = stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff) * inv_sigma;
                        const double deriv = (deriv_1 - deriv_2 + deriv_3) / cdf_n;
                        if (y_room != nullptr) y_room[n - s] = deriv;
                        if (mu_room != nullptr) mu_room[n - s] = -deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = -((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * stan::math::SQRT_TWO) / cdf_n;
                        if (lambda_room != nullptr) lambda_room[n - s] = exp_term * (stan::math::INV_SQRT_TWO_PI * sigma_dbl * exp_term_2 - (v * sigma_dbl - diff) * erf_calc) / cdf_n;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
