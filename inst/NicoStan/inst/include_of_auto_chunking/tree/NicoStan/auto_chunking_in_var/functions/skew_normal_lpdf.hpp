#pragma once
//// skew_normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/skew_normal_lpdf.hpp, term for term and in its order (z = (y - mu) / sigma,
//// log(erfc(-alpha z / sqrt(2))), the summands of the log density and its partials), one row at a time, written into
//// the store of the evaluation made once instead of the containers Stan makes. The forward runs the value and each
//// row's partials chunk by chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint
//// times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lpdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha) {

      using stan::math::erfc;
      using stan::math::include_summand;
      static constexpr const char* function = "skew_normal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Shape paramter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, alpha));
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
          + bytes_of_a_row_of<T_shape>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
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
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      //// (Stan's summands, each over the N rows: log(erfc(-alpha z / sqrt(2))), log(sigma) and z squared; Stan's
      ////  sum(...) * N / size(...) of a scalar is its sum over the N rows)
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool y_mu_sigma_summand = include_summand<propto, T_y, T_loc, T_scale>::value;
      double sum_log_erfc_alpha_z = 0.0;
      double sum_log_sigma = 0.0;
      double sum_square_z = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of skew_normal_lpdf on each chunk, term for term: inv_sigma = inv(sigma),
      ////  y_minus_mu_over_sigma = (y - mu) inv_sigma, log_erfc_alpha_z = log(erfc(-alpha z INV_SQRT_TWO)), the sums of
      ////  log_erfc_alpha_z, log(sigma) (a scalar's log once, times N after the chunks, as Stan's sum(...) N / size) and
      ////  square(z), sq, ex, deriv_logerf, deriv_y_loc and the partials; its to_ref intermediates held in the one
      ////  workspace of the chunks, taken once and reused for every chunk. Stan's erfc is its scalar erfc on each
      ////  element, as apply_scalar_unary runs it. A chunk that fails Stan's checks takes no maths, as Stan's checks
      ////  throw first)
      const auto erfc_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return stan::math::erfc(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return stan::math::erfc(x); });
            }
      };
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_z, w_log_erfc_alpha_z, w_deriv_logerf, w_deriv_y_loc;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            //// (Stan's checks: y not nan, mu finite, alpha finite, sigma positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity))
                               && every_one_of(sigma_val > 0.0);
            if (!every_row_checks) continue;
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_minus_mu_over_sigma = w_z.hold((y_val - mu_val) * inv_sigma, n);
            const auto log_erfc_alpha_z = w_log_erfc_alpha_z.hold(
                log_of(erfc_of(-alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO)), n);
            sum_log_erfc_alpha_z += sum_of_the_chunk(log_erfc_alpha_z, n);
            if constexpr (sigma_summand) {
                  if (sigma_o.is_a_column) sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if constexpr (y_mu_sigma_summand) {
                  sum_square_z += sum_of_the_chunk(y_minus_mu_over_sigma * y_minus_mu_over_sigma, n);
            }
            //// (Stan's partials)
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || alpha_has_vars) {
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || alpha_takes_it_here) {
                        const auto alpha_z_over_sqrt_two = alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                        //// (cut IL1m b: stock's to_ref_if (:87-91), the hold iff (y or mu) + sigma + alpha of vars count at
                        ////  least 2, else the lazy expression, so each consumer's exp is stock's: std::exp inside sigma's int
                        ////  line, the packet exp elsewhere. Before, the hold always, kept)
                        // const auto deriv_logerf = w_deriv_logerf.hold(stan::math::SQRT_TWO_OVER_SQRT_PI
                        //                                                   * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z),
                        //                                               n);
                        const auto deriv_logerf = [&]() {
                              if constexpr (static_cast<int>(y_has_vars || mu_has_vars) + static_cast<int>(sigma_has_vars) + static_cast<int>(alpha_has_vars) >= 2) {
                                    return w_deriv_logerf.hold(stan::math::SQRT_TWO_OVER_SQRT_PI
                                                                   * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z),
                                                               n);
                              } else {
                                    return stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z);
                              }
                        }();
                        if constexpr (y_has_vars || mu_has_vars) {
                              if (y_takes_it_here || mu_takes_it_here) {
                                    const auto deriv_y_loc
                                        = w_deriv_y_loc.hold((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma, n);
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, n, -deriv_y_loc);
                                    }
                                    if constexpr (mu_has_vars) {
                                          take_the_partials_of_the_chunk(mu_o, s, n, deriv_y_loc);
                                    }
                              }
                        }
                        if constexpr (sigma_has_vars) {
                              //// (cut IL1m: stock's int 1 (:114), so a one-number sigma's sum has stock's flags)
                              take_the_partials_of_the_chunk(sigma_o, s, n,
                                                             ((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * y_minus_mu_over_sigma - 1) * inv_sigma);
                        }
                        if constexpr (alpha_has_vars) {
                              take_the_partials_of_the_chunk(alpha_o, s, n, deriv_logerf * y_minus_mu_over_sigma);
                        }
                  }
            }
      }
      //// (a scalar sigma's log, once, times N, as Stan's sum(log(sigma)) N / size(sigma))
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * static_cast<double>(R);
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_val = y_o.value(i);
                  const double mu_val = mu_o.value(i);
                  const double sigma_val = sigma_o.value(i);
                  const double alpha_val = alpha_o.value(i);
                  //// (Stan's checks: y not nan, mu finite, alpha finite, sigma positive; a row that fails one is not
                  ////  run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_val) || !std::isfinite(mu_val) || !std::isfinite(alpha_val) || !(sigma_val > 0)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double inv_sigma = 1.0 / sigma_val;
                  const double y_minus_mu_over_sigma = (y_val - mu_val) * inv_sigma;
                  const double log_erfc_alpha_z = std::log(erfc(-alpha_val * y_minus_mu_over_sigma
                                                                * stan::math::INV_SQRT_TWO));
                  sum_log_erfc_alpha_z += log_erfc_alpha_z;
                  if constexpr (sigma_summand) {
                        sum_log_sigma += std::log(sigma_val);
                  }
                  if constexpr (y_mu_sigma_summand) {
                        sum_square_z += y_minus_mu_over_sigma * y_minus_mu_over_sigma;
                  }
                  //// (Stan's partials: deriv_logerf = SQRT_TWO_OVER_SQRT_PI exp(-(alpha z / sqrt(2))^2 - log_erfc);
                  ////  d/dy = -(z - deriv_logerf alpha) / sigma, d/dmu = (z - deriv_logerf alpha) / sigma,
                  ////  d/dsigma = ((z - deriv_logerf alpha) z - 1) / sigma, d/dalpha = deriv_logerf z)
                  const double alpha_z_over_sqrt_two = alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                  const double sq = alpha_z_over_sqrt_two * alpha_z_over_sqrt_two;
                  const double ex = std::exp(-sq - log_erfc_alpha_z);
                  const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * ex;
                  if constexpr (y_has_vars || mu_has_vars) {
                        const double deriv_y_loc = (y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -deriv_y_loc);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, deriv_y_loc);
                        }
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(
                            i, ((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * y_minus_mu_over_sigma - 1)
                                   * inv_sigma);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, deriv_logerf * y_minus_mu_over_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      double logp = sum_log_erfc_alpha_z;
      if constexpr (include_summand<propto>::value) {
            logp -= stan::math::HALF_LOG_TWO_PI * static_cast<double>(R);
      }
      //// (cut SN1sn: stock's sum(log(sigma)) * N / size(sigma) (:79) and sum(square(z)) * 0.5 * N / max_size(y, mu,
      ////  sigma) (:82), left to right; when y, mu and sigma are all one number stock's z is one value, (y - mu) *
      ////  inv(sigma), squared once. The lines before, kept)
      const double N_of_the_rows = static_cast<double>(R);
      if constexpr (sigma_summand) {
            // logp -= sum_log_sigma;
            logp -= sigma_o.is_a_column ? sum_log_sigma * N_of_the_rows / static_cast<double>(stan::math::size(sigma))
                                        : sum_log_sigma;
      }
      if constexpr (y_mu_sigma_summand) {
            // logp -= sum_square_z * 0.5;
            if (y_o.is_a_column || mu_o.is_a_column || sigma_o.is_a_column) {
                  logp -= sum_square_z * 0.5 * N_of_the_rows / static_cast<double>(stan::math::max_size(y, mu, sigma));
            } else {
                  const double z = (y_o.number - mu_o.number) * (1.0 / sigma_o.number);
                  logp -= z * z * 0.5 * N_of_the_rows;
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of skew_normal_lpdf, as the chunk loop above takes them (prim/prob/skew_normal_lpdf.hpp
            ////  :86-112), with z = (y - mu) / sigma and deriv_logerf = sqrt(2 / pi) exp(-(alpha z / sqrt 2)^2 - log
            ////  erfc(-alpha z / sqrt 2)): -(z - deriv_logerf alpha) / sigma for y, its negative for mu, ((z - deriv_logerf
            ////  alpha) z - 1) / sigma for sigma, deriv_logerf z for alpha; the operands' values from their own records,
            ////  nothing captured)
            //// (cut KL1snp: the lines run stock's to_ref sequence into the forward's own pieces, as CF1emn: inv_sigma,
            ////  y_minus_mu_over_sigma, log_erfc_alpha_z (std::log of std::erfc on each element, as stock's log of
            ////  apply_scalar_unary's erfc); deriv_logerf with Eigen's exp into log_erfc_alpha_z's piece (its last read);
            ////  then y, mu, sigma and alpha, in that order, each into its own room, a held column copied first into its own
            ////  room. The row loop of std::exp before, kept below, no longer reached)
            const auto lines = [erfc_of, piece_of_inv_sigma = w_inv_sigma, piece_of_z = w_z, piece_of_log_erfc_alpha_z = w_log_erfc_alpha_z](const operand_run_by_chunks* operands,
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
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr)
                                                   && (!alpha_is_held_here || alpha_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr || alpha_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("skew_normal_lpdf's lines with a held column and no room for its values", m);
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
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_alpha = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("skew_normal_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& alpha_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + alpha_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("skew_normal_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto y_minus_mu_over_sigma = into_its_piece(piece_of_z, (y_val - mu_val) * inv_sigma);
                                    const auto log_erfc_alpha_z = into_its_piece(piece_of_log_erfc_alpha_z, log_of(erfc_of(-alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO)));
                                    const auto alpha_z_over_sqrt_two = alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                                    const auto deriv_logerf = into_its_piece(piece_of_log_erfc_alpha_z, stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z));
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = -((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma);
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = (y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = ((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * y_minus_mu_over_sigma - 1.0) * inv_sigma;
                                    }
                                    if (alpha_room != nullptr) {
                                          partials_of_a_chunk(alpha_room, m) = deriv_logerf * y_minus_mu_over_sigma;
                                    }
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, array_of_a_chunk(values_of_alpha, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, alpha_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    with_alpha(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    with_alpha(y_val, mu_val, sigma_r.value(s));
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
                        const double alpha_dbl = alpha_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double z = (y_r.value(n) - mu_r.value(n)) * inv_sigma;
                        const double log_erfc_alpha_z = std::log(std::erfc(-alpha_dbl * z * stan::math::INV_SQRT_TWO));
                        const double alpha_z_over_sqrt_two = alpha_dbl * z * stan::math::INV_SQRT_TWO;
                        const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z);
                        const double deriv_y_loc = (z - deriv_logerf * alpha_dbl) * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -deriv_y_loc;
                        if (mu_room != nullptr) mu_room[n - s] = deriv_y_loc;
                        if (sigma_room != nullptr) sigma_room[n - s] = ((z - deriv_logerf * alpha_dbl) * z - 1.0) * inv_sigma;
                        if (alpha_room != nullptr) alpha_room[n - s] = deriv_logerf * z;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
