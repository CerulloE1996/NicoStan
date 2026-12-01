#pragma once
//// normal_sufficient_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/normal_sufficient_lpdf.hpp, term for term (sigma_squared =
//// sigma^2, diff = mu - y_bar, cons_expr = s_squared + n diff^2; the log density -sum(cons_expr / (2 sigma_squared)),
//// NEG_LOG_SQRT_TWO_PI sum(n), - sum(n log(sigma)); the partials n diff / sigma_squared of y_bar and its negative of
//// mu, -0.5 / sigma_squared of s_squared, (cons_expr / sigma_squared - n) / sigma of sigma), each row's own, Stan's
//// broadcast of a scalar summed row by row as its N / size factors sum it, written into the store of the evaluation
//// made once instead of the arrays Stan makes. The counts n_obs are read in place as data. The forward runs the value
//// and each row's partials chunk by chunk (the calculator's chunk length); the one node's reverse adds the adjoint
//// times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_s, typename T_n, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_s, T_loc, T_scale> normal_sufficient_lpdf_by_chunks(const T_y& y_bar,
                                                                               const T_s& s_squared,
                                                                               const T_n& n_obs,
                                                                               const T_loc& mu,
                                                                               const T_scale& sigma) {

      using stan::math::include_summand;
      static constexpr const char* function = "normal_sufficient_lpdf";
      stan::math::check_consistent_sizes(function, "Location parameter sufficient statistic", y_bar,
                                         "Scale parameter sufficient statistic", s_squared, "Number of observations",
                                         n_obs, "Location parameter", mu, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y_bar, s_squared, n_obs, mu, sigma));
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      //// (the chunk length by his calculator, recipe "rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row)")
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_s>() + bytes_of_a_row_of<T_n>()
                                      + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the counts, read in place; operands 0, 1, 2, 3: y_bar, s_squared, mu, sigma)
      stan::scalar_seq_view<T_n> n_vec(n_obs);
      operand_run_by_chunks o[4] = {operand_of(y_bar, R), operand_of(s_squared, R), operand_of(mu, R),
                                    operand_of(sigma, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& s_o = o[1];
      operand_run_by_chunks& mu_o = o[2];
      operand_run_by_chunks& sigma_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool s_has_vars = !stan::is_constant_all<T_s>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      double sum_of_the_scaled_cons_expr = 0.0;
      double sum_of_n = 0.0;
      double sum_of_n_log_sigma = 0.0;
      bool every_row_checks = true;
      //// (cut SN1ns: stock's N / max_size(y_bar, mu, n_obs, sigma), an integer quotient (:121); max_size 1 means every
      ////  one of them a number, and the mean partials one number; s_squared and sigma both numbers, one s partial)
      const std::size_t max_size_of_the_mean_operands = stan::math::max_size(y_bar, mu, n_obs, sigma);
      const double quotient_of_the_sizes
          = static_cast<double>(static_cast<std::size_t>(R) / max_size_of_the_mean_operands);
      const bool the_mean_partials_are_one_number = max_size_of_the_mean_operands == 1;
      const bool the_s_partial_is_one_number = s_o.is_a_column == false && sigma_o.is_a_column == false;
      //// (cut SN2: a one-number sigma's log taken once, as stock's log(sigma_val) of a scalar (:113); its number is
      ////  set by operand_of)
      const double log_of_the_one_sigma = sigma_o.is_a_column ? 0.0 : std::log(sigma_o.value(0));
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y_bar, s, c);
            fill_the_rows_of(s_o, s_squared, s, c);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(sigma_o, sigma, s, c);
            for (long i = s; i < s + c; i++) {
                  const double y_i = y_o.value(i);
                  const double s_i = s_o.value(i);
                  const double n_i = static_cast<double>(n_vec[i]);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: y_bar finite, s_squared finite and nonnegative, n positive finite, mu finite,
                  ////  sigma positive finite)
                  every_row_checks = every_row_checks && std::isfinite(y_i) && std::isfinite(s_i) && s_i >= 0
                      && std::isfinite(n_i) && n_i > 0 && std::isfinite(mu_i) && std::isfinite(sigma_i)
                      && sigma_i > 0;
                  const double sigma_squared = sigma_i * sigma_i;
                  const double diff = mu_i - y_i;
                  const double cons_expr = s_i + n_i * diff * diff;
                  sum_of_the_scaled_cons_expr += cons_expr / (2 * sigma_squared);
                  sum_of_n += n_i;
                  if constexpr (include_summand<propto, T_scale>::value) {
                        sum_of_n_log_sigma += n_i * (sigma_o.is_a_column ? std::log(sigma_i) : log_of_the_one_sigma);
                  }
                  //// (cut SN1ns: stock's common_derivative = N / max_size(y_bar, mu, n_obs, sigma) * n / sigma_squared *
                  ////  diff (:121-123), the integer quotient first; when that max_size is 1 the partials are one number,
                  ////  set once after the chunks. A one-number s_squared with a one-number sigma takes stock's one
                  ////  -0.5 / sigma_squared * N / size(sigma) (:144), set once after the chunks. The rows' lines before,
                  ////  kept)
                  if constexpr (y_has_vars || mu_has_vars) {
                        // const double common_derivative = n_i / sigma_squared * diff;
                        if (the_mean_partials_are_one_number == false) {
                              const double common_derivative = quotient_of_the_sizes * n_i / sigma_squared * diff;
                              if constexpr (mu_has_vars) {
                                    mu_o.take_the_partial(i, -common_derivative);
                              }
                              if constexpr (y_has_vars) {
                                    y_o.take_the_partial(i, common_derivative);
                              }
                        }
                  }
                  if constexpr (s_has_vars) {
                        // s_o.take_the_partial(i, -0.5 / sigma_squared);
                        if (the_s_partial_is_one_number == false) s_o.take_the_partial(i, -0.5 / sigma_squared);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, (cons_expr / sigma_squared - n_i) / sigma_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stans_check_on_the_rows(function, "Location parameter sufficient statistic", y_o, R,
                                    stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter sufficient statistic", s_o, R,
                                    stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter sufficient statistic", s_o, R,
                                    stans_check_of_a_row::nonnegative);
            stan::math::check_positive_finite(function, "Number of observations", n_obs);
            stans_check_on_the_rows(function, "Location parameter", mu_o, R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", sigma_o, R, stans_check_of_a_row::positive_finite);
      }
      //// (Stan's log density, its terms in its order)
      double logp = -sum_of_the_scaled_cons_expr;
      //// (cut SN1ns: stock's NEG_LOG_SQRT_TWO_PI * sum(n_obs) * N / size(n_obs) and sum(n_obs log(sigma)) * N /
      ////  max_size(n_obs, sigma), left to right (:110-113); a one-number operand's sum is its one term. The terms
      ////  before, kept)
      const double N_of_the_rows = static_cast<double>(R);
      const bool n_is_one_number = stan::math::size(n_obs) == 1 && R > 1;
      if constexpr (include_summand<propto>::value) {
            // logp += stan::math::NEG_LOG_SQRT_TWO_PI * sum_of_n;
            const double S_n = n_is_one_number ? static_cast<double>(n_vec[0]) : sum_of_n;
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * S_n * N_of_the_rows / static_cast<double>(stan::math::size(n_obs));
      }
      if constexpr (include_summand<propto, T_scale>::value) {
            // logp -= sum_of_n_log_sigma;
            const double S_n_log_sigma = (n_is_one_number && sigma_o.is_a_column == false && R > 0)
                                             ? static_cast<double>(n_vec[0]) * std::log(sigma_o.value(0))
                                             : sum_of_n_log_sigma;
            logp -= S_n_log_sigma * N_of_the_rows / static_cast<double>(stan::math::max_size(n_obs, sigma));
      }
      //// (cut SN1ns: the one-number partials, stock's one number, from row 0)
      if (R > 0) {
            const double sigma_0 = sigma_o.value(0);
            const double sigma_squared_0 = sigma_0 * sigma_0;
            if constexpr (y_has_vars || mu_has_vars) {
                  if (the_mean_partials_are_one_number) {
                        const double diff_0 = mu_o.value(0) - y_o.value(0);
                        const double common_derivative
                            = quotient_of_the_sizes * static_cast<double>(n_vec[0]) / sigma_squared_0 * diff_0;
                        if constexpr (mu_has_vars) mu_o.partial_of_the_scalar = -common_derivative;
                        if constexpr (y_has_vars) y_o.partial_of_the_scalar = common_derivative;
                  }
            }
            if constexpr (s_has_vars) {
                  if (the_s_partial_is_one_number) {
                        s_o.partial_of_the_scalar = -0.5 / sigma_squared_0 * N_of_the_rows / static_cast<double>(stan::math::size(sigma));
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
