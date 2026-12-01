#pragma once
//// skew_normal_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/skew_normal_lccdf.hpp, term for term and in its order (diff =
//// (y - mu) / sigma, scaled_diff = diff / sqrt 2, ccdf_log_ = 1 - 0.5 erfc(-scaled_diff) + 2 owens_t(diff, alpha), the
//// log ccdf sum(log ccdf_log_), its partials through rep_deriv), written into the store of the evaluation made once
//// instead of the containers Stan makes. The forward runs the value and each row's partials chunk by chunk; the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lccdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha) {

      static constexpr const char* function = "skew_normal_lccdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", sigma, "Shape paramter", alpha);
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
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of skew_normal_lccdf on each chunk, term for term: diff = (y_val - mu_val) / sigma_val,
      ////  scaled_diff = diff / SQRT_TWO, ccdf_log_ = 1 - 0.5 erfc(-scaled_diff) + 2 owens_t(diff, alpha_val) and
      ////  diff_square held in the one workspace of the chunks (Stan's to_ref), sum(log(ccdf_log_)), rep_deriv =
      ////  (erf(alpha_val scaled_diff) + 1) INV_SQRT_TWO_PI / (ccdf_log_ sigma_val) exp(-0.5 diff_square) and the
      ////  partials -rep_deriv, rep_deriv diff, rep_deriv, and of alpha 2 exp(-0.5 diff_square (1 + alpha_square)) /
      ////  ((1 + alpha_square) TWO_PI ccdf_log_); a scalar operand's terms are numbers)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_diff, w_scaled_diff, w_ccdf_log_, w_diff_square, w_rep_deriv;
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
            //// (Stan's checks: y not NaN (equal to itself); mu finite; sigma positive; alpha finite)
            const bool this_chunk_checks = every_one_of(y_val == y_val)
                                           && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                                           && every_one_of(sigma_val > 0.0)
                                           && every_one_of((alpha_val > -infinity) && (alpha_val < infinity));
            every_row_checks = every_row_checks && this_chunk_checks;
            //// (a chunk with a row out of bounds is not computed, as before: Stan's checks throw Stan's message after
            ////  the chunks, never owens_t's)
            if (!this_chunk_checks) continue;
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
                        const double a_dbl = diff;
                        return alpha_val.unaryExpr([a_dbl](const double x) { return stan::math::owens_t(a_dbl, x); });
                  } else if constexpr (b_sc) {
                        const double b_dbl = alpha_val;
                        return diff.unaryExpr([b_dbl](const double x) { return stan::math::owens_t(x, b_dbl); });
                  } else {
                        return diff.binaryExpr(alpha_val, [](const double h, const double a) { return stan::math::owens_t(h, a); });
                  }
            }();
            const auto ccdf_log_ = w_ccdf_log_.hold(1.0 - 0.5 * erfc_part + 2.0 * owens_part, n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(ccdf_log_)>>::value) {
                  //// (every operand a scalar: Stan's sum of one log)
                  ccdf_log += std::log(ccdf_log_);
            } else {
                  //// (cut SQ1o: stock holds ccdf_log_ only when alpha has vars; else it is a lazy expression of erfc and
                  ////  owens_t lambdas, no packets, so log is std::log each element and the sum (:67) is sequential)
                  if constexpr (alpha_has_vars) {
                        ccdf_log += sum_of_the_chunk(log_of(ccdf_log_), n);
                  } else {
                        add_the_sum_of_the_chunk(ccdf_log, ccdf_log_.unaryExpr([](const double v) { return std::log(v); }), n);
                  }
            }
            const auto diff_square = w_diff_square.hold(diff * diff, n);
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                  const auto erf_arg = alpha_val * scaled_diff;
                  const auto rep_deriv = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(erf_arg)>>::value) {
                              return w_rep_deriv.hold((std::erf(static_cast<double>(erf_arg)) + 1.0)
                                                          * stan::math::INV_SQRT_TWO_PI / (ccdf_log_ * sigma_val)
                                                          * exp_of(-0.5 * diff_square), n);
                        } else {
                              return w_rep_deriv.hold((erf_arg.unaryExpr([](const double x) { return std::erf(x); }) + 1.0)
                                                          * stan::math::INV_SQRT_TWO_PI / (ccdf_log_ * sigma_val)
                                                          * exp_of(-0.5 * diff_square), n);
                        }
                  }();
                  if constexpr (y_has_vars) {
                        take_the_partials_of_the_chunk(y_o, c, n, -rep_deriv);
                  }
                  if constexpr (sigma_has_vars) {
                        take_the_partials_of_the_chunk(sigma_o, c, n, rep_deriv * diff);
                  }
                  if constexpr (mu_has_vars) {
                        take_the_partials_of_the_chunk(mu_o, c, n, rep_deriv);
                  }
            }
            if constexpr (alpha_has_vars) {
                  const auto alpha_square = alpha_val * alpha_val;
                  take_the_partials_of_the_chunk(alpha_o, c, n,
                                                 2.0 * exp_of(-0.5 * diff_square * (1.0 + alpha_square))
                                                     / ((1.0 + alpha_square) * stan::math::TWO_PI * ccdf_log_));
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long c = 0; c < 0; c += rows_of_a_chunk) {
            const long n = std::min(R - c, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, c, n);
            fill_the_rows_of(mu_o, mu, c, n);
            fill_the_rows_of(sigma_o, sigma, c, n);
            fill_the_rows_of(alpha_o, alpha, c, n);
            for (long i = c; i < c + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive; alpha finite)
                  //// (a row out of bounds is not computed: Stan's checks throw Stan's message after the rows)
                  const bool row_checks = !std::isnan(y_i) && std::isfinite(mu_i) && sigma_i > 0
                      && std::isfinite(alpha_i);
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  //// (Stan's own values, row n)
                  const double diff = (y_i - mu_i) / sigma_i;
                  const double scaled_diff = diff / stan::math::SQRT_TWO;
                  const double ccdf_log_n
                      = 1.0 - 0.5 * stan::math::erfc(-scaled_diff) + 2 * stan::math::owens_t(diff, alpha_i);
                  ccdf_log += std::log(ccdf_log_n);
                  //// (Stan's partials, row n)
                  const double diff_square = diff * diff;
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const double rep_deriv = (stan::math::erf(alpha_i * scaled_diff) + 1)
                                                 * stan::math::INV_SQRT_TWO_PI / (ccdf_log_n * sigma_i)
                                                 * std::exp(-0.5 * diff_square);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -rep_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(i, rep_deriv * diff);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, rep_deriv);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        const double alpha_square = alpha_i * alpha_i;
                        alpha_o.take_the_partial(i, 2.0 * std::exp(-0.5 * diff_square * (1.0 + alpha_square))
                                                        / ((1 + alpha_square) * stan::math::TWO_PI * ccdf_log_n));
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
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
