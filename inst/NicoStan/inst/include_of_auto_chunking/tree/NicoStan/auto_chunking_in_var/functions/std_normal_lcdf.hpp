#pragma once
//// std_normal_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/std_normal_lcdf.hpp, its own lines and order for each row (the log cdf by
//// its ranges of scaled_y, Cody's approximation in the far left tail, and the piecewise partial dnlcdf), the running
//// lcdf kept as Stan keeps it (a nan sum set to 0, an overflow setting it to minus infinity), written into the store
//// of the evaluation made once instead of Stan's partials. The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/pow.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

template <typename T_y>
stan::return_type_t<T_y> std_normal_lcdf_by_chunks(const T_y& y) {

      using T_partials_return = double;
      using stan::math::erfc;
      using stan::math::is_not_nan;
      using stan::math::log1p;
      using stan::math::square;
      using std::exp;
      using std::fabs;
      using std::log;
      using std::pow;
      static constexpr const char* function = "std_normal_lcdf";
      const long R = static_cast<long>(stan::math::size(y));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      //// (kind 3 for a column of vars when the partials room of N would exceed a chunk: the reverse works the chunk's
      ////  partials out again from the values and nothing N-sized is written; as std_normal_lpdf.hpp :22-29)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operand 0: y)
      operand_run_by_chunks o[1] = {operand_of(y, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      T_partials_return lcdf(0.0);
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: y the one column of vars, when it can take its partials in the
      ////  forward (the operand's own test): each row's partial goes into the block's gradient in the forward, the
      ////  chunk's rows assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      if constexpr (y_has_vars) {
            if (y_o.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &y_o;
                  y_o.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, n);
            for (long i = s; i < s + n; i++) {
                  const T_partials_return y_dbl = y_o.value(i);
                  //// (Stan's check: y not nan; a row that fails it is not run, and Stan's own check throws after the
                  ////  chunks)
                  if (std::isnan(y_dbl)) {
                        every_row_checks = false;
                        //// (cut FWP1-FW: a row skipped in an assigned chunk is written 0, as the zeroing would have left it)
                        if (the_rows_are_assigned) gradient_of_the_column[i] = 0.0;
                        continue;
                  }
                  //// (Stan's own lines of the row, the log cdf)
                  const T_partials_return scaled_y = y_dbl * stan::math::INV_SQRT_TWO;
                  const T_partials_return x2 = square(scaled_y);

                  if (scaled_y > 0.0) {
                        lcdf += log1p(-0.5 * erfc(scaled_y));
                        if (!is_not_nan(lcdf)) {
                              lcdf = 0;
                        }
                  } else if (scaled_y > -20.0) {
                        lcdf += log(erfc(-scaled_y)) + stan::math::LOG_HALF;
                  } else if (10.0 * log(fabs(scaled_y)) < log(std::numeric_limits<T_partials_return>::max())) {
                        const T_partials_return x4 = pow(scaled_y, 4);
                        const T_partials_return x6 = pow(scaled_y, 6);
                        const T_partials_return x8 = pow(scaled_y, 8);
                        const T_partials_return x10 = pow(scaled_y, 10);
                        const T_partials_return temp_p
                            = 0.000658749161529837803157 + 0.0160837851487422766278 / x2
                              + 0.125781726111229246204 / x4 + 0.360344899949804439429 / x6
                              + 0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
                        const T_partials_return temp_q
                            = -0.00233520497626869185443 - 0.0605183413124413191178 / x2
                              - 0.527905102951428412248 / x4 - 1.87295284992346047209 / x6
                              - 2.56852019228982242072 / x8 - 1.0 / x10;
                        lcdf += stan::math::LOG_HALF + log(stan::math::INV_SQRT_PI + (temp_p / temp_q) / x2)
                                - log(-scaled_y) - x2;
                  } else {
                        lcdf = stan::math::negative_infinity();
                  }

                  //// (Stan's own lines of the row, the partial dnlcdf by its pieces, only when y takes its partial here:
                  ////  a column of kind 3 takes it in the reverse, from the lines below)
                  if (y_takes_it_here || gradient_of_the_column != nullptr) {
                        T_partials_return dnlcdf = 0.0;
                        T_partials_return t = 0.0;
                        T_partials_return t2 = 0.0;
                        T_partials_return t4 = 0.0;

                        if (scaled_y > 2.9) {
                              t = 1.0 / (1.0 + 0.3275911 * scaled_y);
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = stan::math::INV_SQRT_PI
                                       / (exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                          + 1.453152027 * t2 * t - 1.061405429 * t4);
                        } else if (scaled_y > 2.5) {
                              t = scaled_y - 2.7;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                       - 0.008029540137 * t2 * t + 0.008232190507 * t4
                                       - 0.005692364250 * t4 * t + 0.002399496363 * pow(t, 6);
                        } else if (scaled_y > 2.1) {
                              t = scaled_y - 2.3;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                       - 0.03326906904 * t2 * t + 0.02482478940 * t4
                                       - 0.009883071924 * t4 * t - 0.0002771362254 * pow(t, 6);
                        } else if (scaled_y > 1.5) {
                              t = scaled_y - 1.85;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                       - 0.09274533184 * t2 * t + 0.03543327418 * t4
                                       + 0.005644855518 * t4 * t - 0.01111434424 * pow(t, 6);
                        } else if (scaled_y > 0.8) {
                              t = scaled_y - 1.15;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                       - 0.09748053605 * t2 * t - 0.04347986191 * t4
                                       + 0.02182506378 * t4 * t + 0.01074751427 * pow(t, 6);
                        } else if (scaled_y > 0.1) {
                              t = scaled_y - 0.45;
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                       + 0.04700850676 * t2 * t - 0.03478651979 * t4
                                       - 0.01772675404 * t4 * t + 0.0006577254811 * pow(t, 6);
                        } else if (10.0 * log(fabs(scaled_y)) < log(std::numeric_limits<T_partials_return>::max())) {
                              t = 1.0 / (1.0 - 0.3275911 * scaled_y);
                              t2 = square(t);
                              t4 = pow(t, 4);
                              dnlcdf = 2.0 * stan::math::INV_SQRT_PI
                                       / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                          - 1.453152027 * t4 + 1.061405429 * t4 * t);
                              if (scaled_y < -29.0) {
                                    dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y
                                              - 4.2919418242931700;
                              } else if (scaled_y < -17.0) {
                                    dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                                              - 0.0860505264736028 * scaled_y - 1.252783383752970;
                              } else if (scaled_y < -7.0) {
                                    dnlcdf += 0.000471585349920831 * x2 * scaled_y + 0.0296839305424034 * x2
                                              + 0.207402143352332 * scaled_y + 0.425316974683324;
                              } else if (scaled_y < -3.9) {
                                    dnlcdf += -0.0006972280656443 * x2 * scaled_y + 0.0068218494628567 * x2
                                              + 0.0585761964460277 * scaled_y + 0.1034397670201370;
                              } else if (scaled_y < -2.1) {
                                    dnlcdf += -0.0018742199480885 * x2 * scaled_y - 0.0097119598291202 * x2
                                              - 0.0170137970924080 * scaled_y - 0.0100428567412041;
                              }
                        } else {
                              dnlcdf = stan::math::positive_infinity();
                        }

                        if (y_takes_it_here) y_o.take_the_partial(i, dnlcdf * stan::math::INV_SQRT_TWO);
                        //// (cut FWP1-FW: y's own partial of the row into the block's gradient, Stan's line above)
                        if (gradient_of_the_column != nullptr) {
                              if (the_rows_are_assigned) gradient_of_the_column[i] = dnlcdf * stan::math::INV_SQRT_TWO;
                              else gradient_of_the_column[i] += dnlcdf * stan::math::INV_SQRT_TWO;
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of std_normal_lcdf, as the element loop above takes it (prim/prob/std_normal_lcdf.hpp
            ////  :101-194): scaled_y = y / sqrt 2, dnlcdf by Stan's piecewise ranges, then dnlcdf / sqrt 2; y's values
            ////  from its own record, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  double* const y_room = rooms[0];
                  if (y_room == nullptr) return;
                  for (long i = s; i < s + m; i++) {
                        const double scaled_y = y_r.value(i) * stan::math::INV_SQRT_TWO;
                        const double x2 = stan::math::square(scaled_y);
                        double dnlcdf = 0.0;
                        double t = 0.0;
                        double t2 = 0.0;
                        double t4 = 0.0;
                        if (scaled_y > 2.9) {
                              t = 1.0 / (1.0 + 0.3275911 * scaled_y);
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = stan::math::INV_SQRT_PI
                                       / (std::exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                          + 1.453152027 * t2 * t - 1.061405429 * t4);
                        } else if (scaled_y > 2.5) {
                              t = scaled_y - 2.7;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                       - 0.008029540137 * t2 * t + 0.008232190507 * t4
                                       - 0.005692364250 * t4 * t + 0.002399496363 * std::pow(t, 6);
                        } else if (scaled_y > 2.1) {
                              t = scaled_y - 2.3;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                       - 0.03326906904 * t2 * t + 0.02482478940 * t4
                                       - 0.009883071924 * t4 * t - 0.0002771362254 * std::pow(t, 6);
                        } else if (scaled_y > 1.5) {
                              t = scaled_y - 1.85;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                       - 0.09274533184 * t2 * t + 0.03543327418 * t4
                                       + 0.005644855518 * t4 * t - 0.01111434424 * std::pow(t, 6);
                        } else if (scaled_y > 0.8) {
                              t = scaled_y - 1.15;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                       - 0.09748053605 * t2 * t - 0.04347986191 * t4
                                       + 0.02182506378 * t4 * t + 0.01074751427 * std::pow(t, 6);
                        } else if (scaled_y > 0.1) {
                              t = scaled_y - 0.45;
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                       + 0.04700850676 * t2 * t - 0.03478651979 * t4
                                       - 0.01772675404 * t4 * t + 0.0006577254811 * std::pow(t, 6);
                        } else if (10.0 * std::log(std::fabs(scaled_y)) < std::log(std::numeric_limits<double>::max())) {
                              t = 1.0 / (1.0 - 0.3275911 * scaled_y);
                              t2 = stan::math::square(t);
                              t4 = std::pow(t, 4);
                              dnlcdf = 2.0 * stan::math::INV_SQRT_PI
                                       / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                          - 1.453152027 * t4 + 1.061405429 * t4 * t);
                              if (scaled_y < -29.0) {
                                    dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y
                                              - 4.2919418242931700;
                              } else if (scaled_y < -17.0) {
                                    dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                                              - 0.0860505264736028 * scaled_y - 1.252783383752970;
                              } else if (scaled_y < -7.0) {
                                    dnlcdf += 0.000471585349920831 * x2 * scaled_y + 0.0296839305424034 * x2
                                              + 0.207402143352332 * scaled_y + 0.425316974683324;
                              } else if (scaled_y < -3.9) {
                                    dnlcdf += -0.0006972280656443 * x2 * scaled_y + 0.0068218494628567 * x2
                                              + 0.0585761964460277 * scaled_y + 0.1034397670201370;
                              } else if (scaled_y < -2.1) {
                                    dnlcdf += -0.0018742199480885 * x2 * scaled_y - 0.0097119598291202 * x2
                                              - 0.0170137970924080 * scaled_y - 0.0100428567412041;
                              }
                        } else {
                              dnlcdf = stan::math::positive_infinity();
                        }
                        y_room[i - s] = dnlcdf * stan::math::INV_SQRT_TWO;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(lcdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(lcdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
