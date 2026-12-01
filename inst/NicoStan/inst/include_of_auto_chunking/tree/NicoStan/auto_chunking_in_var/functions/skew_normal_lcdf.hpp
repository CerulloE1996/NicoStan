#pragma once
//// skew_normal_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/skew_normal_lcdf.hpp, term for term and in its order (diff = (y - mu) /
//// sigma, scaled_diff = diff / SQRT_TWO, cdf_log_ = 0.5 erfc(-scaled_diff) - 2 owens_t(diff, alpha), the sum of
//// log(cdf_log_) and its partials), one row at a time, written into the store of the evaluation made once instead of
//// the containers Stan makes. The forward runs the value and each row's partials chunk by chunk, the chunk the
//// calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lcdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha) {

      using stan::math::erf;
      using stan::math::erfc;
      using stan::math::owens_t;
      static constexpr const char* function = "skew_normal_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, alpha));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      //// (operands 0, 1, 2, 3: y, mu, sigma, alpha)
      operand_run_by_chunks o[4] = {operand_of(y, R), operand_of(mu, R), operand_of(sigma, R), operand_of(alpha, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& alpha_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      double cdf_log = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of skew_normal_lcdf on each chunk, term for term: diff = (y_val - mu_val) / sigma_val,
      ////  scaled_diff = diff / SQRT_TWO, cdf_log_ = 0.5 erfc(-scaled_diff) - 2 owens_t(diff, alpha_val), the sum of
      ////  log(cdf_log_); diff_square = square(diff), rep_deriv = (erf(alpha_val scaled_diff) + 1) INV_SQRT_TWO_PI
      ////  exp(-0.5 diff_square) / (sigma_val cdf_log_) and the partials; its to_ref intermediates held in the one
      ////  workspace of the chunks, taken once and reused for every chunk. Once a row fails a check, the result is
      ////  Stan's throw, so the maths of that chunk and of the chunks after it is not made (owens_t could throw its own
      ////  message there); the checks still read every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_diff, w_scaled_diff, w_cdf_log_, w_diff_square, w_rep_deriv;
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
            //// (Stan's checks: y not NaN, mu finite, sigma positive, alpha finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(sigma_val > 0.0)
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity));
            if (!every_row_checks) continue;
            const auto diff = w_diff.hold((y_val - mu_val) / sigma_val, n);
            const auto scaled_diff = w_scaled_diff.hold(diff / stan::math::SQRT_TWO, n);
            const auto neg_scaled_diff = -scaled_diff;
            const auto cdf_log_ = w_cdf_log_.hold(
                0.5 * [&]() {
                      if constexpr (std::is_arithmetic<std::decay_t<decltype(neg_scaled_diff)>>::value) {
                            return stan::math::erfc(static_cast<double>(neg_scaled_diff));
                      } else {
                            return neg_scaled_diff.unaryExpr([](const double x) { return stan::math::erfc(x); });
                      }
                }() - 2.0 * [&]() {
                      constexpr bool h_num = std::is_arithmetic<std::decay_t<decltype(diff)>>::value;
                      constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                      if constexpr (h_num && a_num) {
                            return stan::math::owens_t(static_cast<double>(diff), static_cast<double>(alpha_val));
                      } else if constexpr (a_num) {
                            const double a_number = static_cast<double>(alpha_val);
                            return diff.unaryExpr([a_number](const double x) { return stan::math::owens_t(x, a_number); });
                      } else if constexpr (h_num) {
                            const double h_number = static_cast<double>(diff);
                            return alpha_val.unaryExpr([h_number](const double x) { return stan::math::owens_t(h_number, x); });
                      } else {
                            return diff.binaryExpr(alpha_val, [](const double x, const double y) { return stan::math::owens_t(x, y); });
                      }
                }(),
                n);
            cdf_log += sum_of_the_chunk(log_of(cdf_log_), n);
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || alpha_has_vars) {
                  const auto diff_square = w_diff_square.hold(diff * diff, n);
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const auto alpha_scaled_diff = alpha_val * scaled_diff;
                        const auto rep_deriv
                            = w_rep_deriv.hold(([&]() {
                                                     if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_scaled_diff)>>::value) {
                                                           return stan::math::erf(static_cast<double>(alpha_scaled_diff));
                                                     } else {
                                                           return alpha_scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                     }
                                               }() + 1.0)
                                                   * stan::math::INV_SQRT_TWO_PI * exp_of(-0.5 * diff_square)
                                                   / (sigma_val * cdf_log_),
                                               n);
                        if constexpr (mu_has_vars) {
                              take_the_partials_of_the_chunk(mu_o, s, n, -rep_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              take_the_partials_of_the_chunk(sigma_o, s, n, -rep_deriv * diff);
                        }
                        if constexpr (y_has_vars) {
                              take_the_partials_of_the_chunk(y_o, s, n, rep_deriv);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        const auto alpha_square = alpha_val * alpha_val;
                        take_the_partials_of_the_chunk(alpha_o, s, n,
                                                       -exp_of(-0.5 * diff_square * (1.0 + alpha_square))
                                                           / ((1.0 + alpha_square) * stan::math::pi()) / cdf_log_);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_val = y_o.value(i);
                  const double mu_val = mu_o.value(i);
                  const double sigma_val = sigma_o.value(i);
                  const double alpha_val = alpha_o.value(i);
                  //// (Stan's checks: y not nan, mu finite, sigma positive, alpha finite; a row that fails one is not
                  ////  run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_val) || !std::isfinite(mu_val) || !(sigma_val > 0) || !std::isfinite(alpha_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double diff = (y_val - mu_val) / sigma_val;
                  const double scaled_diff = diff / stan::math::SQRT_TWO;
                  const double erfc_m_scaled_diff = erfc(-scaled_diff);
                  const double owens_t_diff_alpha = owens_t(diff, alpha_val);
                  const double cdf_log_ = 0.5 * erfc_m_scaled_diff - 2 * owens_t_diff_alpha;
                  cdf_log += std::log(cdf_log_);
                  const double diff_square = diff * diff;
                  //// (Stan's partials: rep_deriv = (erf(alpha scaled_diff) + 1) INV_SQRT_TWO_PI exp(-diff^2 / 2) /
                  ////  (sigma cdf_log_); d/dmu = -rep_deriv, d/dsigma = -rep_deriv diff, d/dy = rep_deriv;
                  ////  d/dalpha = -exp(-diff^2 (1 + alpha^2) / 2) / ((1 + alpha^2) pi) / cdf_log_)
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const double erf_alpha_scaled_diff = erf(alpha_val * scaled_diff);
                        const double exp_m_scaled_diff_square = std::exp(-0.5 * diff_square);
                        const double rep_deriv = (erf_alpha_scaled_diff + 1) * stan::math::INV_SQRT_TWO_PI
                                                 * exp_m_scaled_diff_square / (sigma_val * cdf_log_);
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, -rep_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(i, -rep_deriv * diff);
                        }
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, rep_deriv);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        const double alpha_square = alpha_val * alpha_val;
                        alpha_o.take_the_partial(i, -std::exp(-0.5 * diff_square * (1.0 + alpha_square))
                                                        / ((1 + alpha_square) * stan::math::pi()) / cdf_log_);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
