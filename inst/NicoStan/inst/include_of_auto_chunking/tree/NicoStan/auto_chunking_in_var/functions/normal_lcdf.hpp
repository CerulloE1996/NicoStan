#pragma once
//// normal_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/normal_lcdf.hpp, term for term and in its order (scaled_diff, the row's
//// term of cdf_log by its four ranges, the row's dncdf_log by its ranges and its partials), written into the store of
//// the evaluation made once instead of the containers Stan makes. cdf_log is one running number across the chunks in
//// row order, so Stan's resets of it (to 0 when it is not a number, to minus infinity past the last range) act as in
//// Stan. The forward runs the value and each row's partials chunk by chunk (the calculator's chunk length); the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <limits>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lcdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma) {

      using stan::math::INV_SQRT_PI;
      using stan::math::LOG_HALF;
      using stan::math::SQRT_PI;
      using stan::math::SQRT_TWO;
      using stan::math::square;
      using std::exp;
      using std::fabs;
      using std::log;
      using std::pow;
      static constexpr const char* function = "normal_lcdf";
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
      //// (kind 0 when columns_of_vars is 1: forward already has scaled_diff and x2 in registers, so writing 8*R
      ////  partials avoids re-reading y, mu, sigma and recomputing piecewise dncdf_log in reverse; keep kind 3 when two
      ////  or more columns of vars would need 16*R or 24*R partial storage)
      const int kind_of_the_partials
          = columns_of_vars > 1 && columns_of_vars > columns_of_numbers
            && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      const bool a_partial_is_taken_here = y_takes_it_here || mu_takes_it_here || sigma_takes_it_here;
      double cdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const double* const y_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_y>>::value) {
                        return nullptr;
                  } else {
                        return y_o.is_a_column ? values_of_the_chunk(y_o, y, s, n).data() : nullptr;
                  }
            }();
            const double* const mu_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_loc>>::value) {
                        return nullptr;
                  } else {
                        return mu_o.is_a_column ? values_of_the_chunk(mu_o, mu, s, n).data() : nullptr;
                  }
            }();
            const double* const sigma_chunk_ptr = [&]() -> const double* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
                        return nullptr;
                  } else {
                        return sigma_o.is_a_column ? values_of_the_chunk(sigma_o, sigma, s, n).data() : nullptr;
                  }
            }();
            //// (cut FWP1: the one column's place in the block's gradient, its rows of the chunk zeroed where first written)
            double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const long j = i - s;
                  const double y_dbl = y_chunk_ptr != nullptr ? y_chunk_ptr[j] : y_o.number;
                  const double mu_dbl = mu_chunk_ptr != nullptr ? mu_chunk_ptr[j] : mu_o.number;
                  const double sigma_dbl = sigma_chunk_ptr != nullptr ? sigma_chunk_ptr[j] : sigma_o.number;
                  //// (Stan's checks: y not NaN, mu finite, sigma positive)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl) && sigma_dbl > 0;
                  //// (Stan's row: scaled_diff and the row's term of cdf_log by its four ranges)
                  const double scaled_diff = (y_dbl - mu_dbl) / (sigma_dbl * SQRT_TWO);
                  const double sigma_sqrt2 = sigma_dbl * SQRT_TWO;
                  const double x2 = square(scaled_diff);
                  if (scaled_diff > 0.0) {
                        cdf_log += stan::math::log1p(-0.5 * stan::math::erfc(scaled_diff));
                        if (!stan::math::is_not_nan(cdf_log)) {
                              cdf_log = 0;
                        }
                  } else if (scaled_diff > -20.0) {
                        cdf_log += log(stan::math::erfc(-scaled_diff)) + LOG_HALF;
                  } else if (10.0 * log(fabs(scaled_diff)) < log(std::numeric_limits<double>::max())) {
                        const double x4 = pow(scaled_diff, 4);
                        const double x6 = pow(scaled_diff, 6);
                        const double x8 = pow(scaled_diff, 8);
                        const double x10 = pow(scaled_diff, 10);
                        const double temp_p = 0.000658749161529837803157 + 0.0160837851487422766278 / x2
                                              + 0.125781726111229246204 / x4 + 0.360344899949804439429 / x6
                                              + 0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
                        const double temp_q = -0.00233520497626869185443 - 0.0605183413124413191178 / x2
                                              - 0.527905102951428412248 / x4 - 1.87295284992346047209 / x6
                                              - 2.56852019228982242072 / x8 - 1.0 / x10;
                        cdf_log += LOG_HALF + log(INV_SQRT_PI + (temp_p / temp_q) / x2) - log(-scaled_diff) - x2;
                  } else {
                        cdf_log = stan::math::negative_infinity();
                  }
                  //// (Stan's dncdf_log of the row by its ranges and its partials, only for an operand that takes its
                  ////  partial here: a column of kind 3 takes them in the reverse, from the lines below)
                  if (a_partial_is_taken_here || gradient_of_the_column != nullptr) {
                        double dncdf_log = 0.0;
                        double t = 0.0;
                        double t2 = 0.0;
                        double t4 = 0.0;
                        if (scaled_diff > 2.9) {
                              t = 1.0 / (1.0 + 0.3275911 * scaled_diff);
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 1.0
                                          / (SQRT_PI
                                             * (exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                                + 1.453152027 * t2 * t - 1.061405429 * t4));
                        } else if (scaled_diff > 2.5) {
                              t = scaled_diff - 2.7;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                          - 0.008029540137 * t2 * t + 0.008232190507 * t4 - 0.005692364250 * t4 * t
                                          + 0.002399496363 * pow(t, 6);
                        } else if (scaled_diff > 2.1) {
                              t = scaled_diff - 2.3;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                          - 0.03326906904 * t2 * t + 0.02482478940 * t4 - 0.009883071924 * t4 * t
                                          - 0.0002771362254 * pow(t, 6);
                        } else if (scaled_diff > 1.5) {
                              t = scaled_diff - 1.85;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                          - 0.09274533184 * t2 * t + 0.03543327418 * t4 + 0.005644855518 * t4 * t
                                          - 0.01111434424 * pow(t, 6);
                        } else if (scaled_diff > 0.8) {
                              t = scaled_diff - 1.15;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                          - 0.09748053605 * t2 * t - 0.04347986191 * t4 + 0.02182506378 * t4 * t
                                          + 0.01074751427 * pow(t, 6);
                        } else if (scaled_diff > 0.1) {
                              t = scaled_diff - 0.45;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                          + 0.04700850676 * t2 * t - 0.03478651979 * t4 - 0.01772675404 * t4 * t
                                          + 0.0006577254811 * pow(t, 6);
                        } else if (10.0 * log(fabs(scaled_diff)) < log(std::numeric_limits<double>::max())) {
                              t = 1.0 / (1.0 - 0.3275911 * scaled_diff);
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dncdf_log = 2.0
                                          / (SQRT_PI
                                             * (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                                - 1.453152027 * t4 + 1.061405429 * t4 * t));
                              if (scaled_diff < -29.0) {
                                    dncdf_log += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_diff
                                                 - 4.2919418242931700;
                              } else if (scaled_diff < -17.0) {
                                    dncdf_log += 0.0001263257217272 * x2 * scaled_diff + 0.0123586859488623 * x2
                                                 - 0.0860505264736028 * scaled_diff - 1.252783383752970;
                              } else if (scaled_diff < -7.0) {
                                    dncdf_log += 0.000471585349920831 * x2 * scaled_diff + 0.0296839305424034 * x2
                                                 + 0.207402143352332 * scaled_diff + 0.425316974683324;
                              } else if (scaled_diff < -3.9) {
                                    dncdf_log += -0.0006972280656443 * x2 * scaled_diff + 0.0068218494628567 * x2
                                                 + 0.0585761964460277 * scaled_diff + 0.1034397670201370;
                              } else if (scaled_diff < -2.1) {
                                    dncdf_log += -0.0018742199480885 * x2 * scaled_diff - 0.0097119598291202 * x2
                                                 - 0.0170137970924080 * scaled_diff - 0.0100428567412041;
                              }
                        } else {
                              dncdf_log = stan::math::positive_infinity();
                        }
                        if constexpr (y_has_vars) {
                              if (y_takes_it_here) y_o.take_the_partial(i, dncdf_log / sigma_sqrt2);
                        }
                        if constexpr (mu_has_vars) {
                              if (mu_takes_it_here) mu_o.take_the_partial(i, -(dncdf_log / sigma_sqrt2));
                        }
                        if constexpr (sigma_has_vars) {
                              if (sigma_takes_it_here) sigma_o.take_the_partial(i, -(dncdf_log * scaled_diff / sigma_dbl));
                        }
                        //// (cut FWP1: the one column's own partial of the element into the block's gradient, Stan's lines above)
                        if (gradient_of_the_column != nullptr) {
                              if (column_added_in_the_forward == &y_o) {
                                    if (the_rows_are_assigned) gradient_of_the_column[i] = dncdf_log / sigma_sqrt2; else gradient_of_the_column[i] += dncdf_log / sigma_sqrt2;
                              } else if (column_added_in_the_forward == &mu_o) {
                                    if (the_rows_are_assigned) gradient_of_the_column[i] = -(dncdf_log / sigma_sqrt2); else gradient_of_the_column[i] -= dncdf_log / sigma_sqrt2;
                              } else {
                                    if (the_rows_are_assigned) gradient_of_the_column[i] = -(dncdf_log * scaled_diff / sigma_dbl);
                                    else gradient_of_the_column[i] -= dncdf_log * scaled_diff / sigma_dbl;
                              }
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of normal_lcdf, as the element loop above takes them (prim/prob/normal_lcdf.hpp :115-225):
            ////  scaled_diff = (y - mu) / (sigma sqrt 2), dncdf_log by Stan's piecewise ranges, then dncdf_log / (sigma
            ////  sqrt 2) for y, its negative for mu, -dncdf_log scaled_diff / sigma for sigma; the operands' values from
            ////  their own records, nothing captured)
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
                  for (long i = s; i < s + m; i++) {
                        const double sigma_dbl = sigma_r.value(i);
                        const double sigma_sqrt2 = sigma_dbl * stan::math::SQRT_TWO;
                        const double scaled_diff = (y_r.value(i) - mu_r.value(i)) / sigma_sqrt2;
                        const double x2 = stan::math::square(scaled_diff);
                        double dncdf_log = 0.0;
                        double t = 0.0;
                        double t2 = 0.0;
                        double t4 = 0.0;
                        if (scaled_diff > 2.9) {
                              t = 1.0 / (1.0 + 0.3275911 * scaled_diff);
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 1.0
                                          / (stan::math::SQRT_PI
                                             * (std::exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                                + 1.453152027 * t2 * t - 1.061405429 * t4));
                        } else if (scaled_diff > 2.5) {
                              t = scaled_diff - 2.7;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                          - 0.008029540137 * t2 * t + 0.008232190507 * t4 - 0.005692364250 * t4 * t
                                          + 0.002399496363 * std::pow(t, 6);
                        } else if (scaled_diff > 2.1) {
                              t = scaled_diff - 2.3;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                          - 0.03326906904 * t2 * t + 0.02482478940 * t4 - 0.009883071924 * t4 * t
                                          - 0.0002771362254 * std::pow(t, 6);
                        } else if (scaled_diff > 1.5) {
                              t = scaled_diff - 1.85;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                          - 0.09274533184 * t2 * t + 0.03543327418 * t4 + 0.005644855518 * t4 * t
                                          - 0.01111434424 * std::pow(t, 6);
                        } else if (scaled_diff > 0.8) {
                              t = scaled_diff - 1.15;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                          - 0.09748053605 * t2 * t - 0.04347986191 * t4 + 0.02182506378 * t4 * t
                                          + 0.01074751427 * std::pow(t, 6);
                        } else if (scaled_diff > 0.1) {
                              t = scaled_diff - 0.45;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                          + 0.04700850676 * t2 * t - 0.03478651979 * t4 - 0.01772675404 * t4 * t
                                          + 0.0006577254811 * std::pow(t, 6);
                        } else if (10.0 * std::log(std::fabs(scaled_diff)) < std::log(std::numeric_limits<double>::max())) {
                              t = 1.0 / (1.0 - 0.3275911 * scaled_diff);
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dncdf_log = 2.0
                                          / (stan::math::SQRT_PI
                                             * (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                                - 1.453152027 * t4 + 1.061405429 * t4 * t));
                              if (scaled_diff < -29.0) {
                                    dncdf_log += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_diff
                                                 - 4.2919418242931700;
                              } else if (scaled_diff < -17.0) {
                                    dncdf_log += 0.0001263257217272 * x2 * scaled_diff + 0.0123586859488623 * x2
                                                 - 0.0860505264736028 * scaled_diff - 1.252783383752970;
                              } else if (scaled_diff < -7.0) {
                                    dncdf_log += 0.000471585349920831 * x2 * scaled_diff + 0.0296839305424034 * x2
                                                 + 0.207402143352332 * scaled_diff + 0.425316974683324;
                              } else if (scaled_diff < -3.9) {
                                    dncdf_log += -0.0006972280656443 * x2 * scaled_diff + 0.0068218494628567 * x2
                                                 + 0.0585761964460277 * scaled_diff + 0.1034397670201370;
                              } else if (scaled_diff < -2.1) {
                                    dncdf_log += -0.0018742199480885 * x2 * scaled_diff - 0.0097119598291202 * x2
                                                 - 0.0170137970924080 * scaled_diff - 0.0100428567412041;
                              }
                        } else {
                              dncdf_log = stan::math::positive_infinity();
                        }
                        if (y_room != nullptr) y_room[i - s] = dncdf_log / sigma_sqrt2;
                        if (mu_room != nullptr) mu_room[i - s] = -(dncdf_log / sigma_sqrt2);
                        if (sigma_room != nullptr) sigma_room[i - s] = -(dncdf_log * scaled_diff / sigma_dbl);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
