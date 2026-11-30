#pragma once
//// double_exponential_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/double_exponential_lccdf.hpp (its stock body), in its order,
//// written into the store of the evaluation made once, with Stan's inv_sigma of a row worked out in that row instead of
//// Stan's VectorBuilder. The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds
//// the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/double_exponential_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> double_exponential_lccdf_by_chunks(const T_y& y,
                                                                            const T_loc& mu,
                                                                            const T_scale& sigma) {

      using stan::math::inv;
      using stan::math::LOG_HALF;
      using stan::math::log1m;
      using std::exp;
      static constexpr const char* function = "double_exponential_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale Parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, mu, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(mu, R), operand_of(sigma, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's VectorBuilder inv_sigma is as long as sigma: a scalar sigma's inv(sigma) is worked out once, here,
      ////  before the chunks, as stock does; a column's stays one a row)
      constexpr bool sigma_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      const double inv_sigma_of_a_scalar = sigma_is_a_scalar ? inv(sigma_o.number) : 0.0;
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double mu_dbl = mu_o.value(n);
                  const double sigma_dbl = sigma_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  // const double inv_sigma = inv(sigma_dbl);
                  const double inv_sigma = sigma_is_a_scalar ? inv_sigma_of_a_scalar : inv(sigma_dbl);
                  const double scaled_diff = (y_dbl - mu_dbl) * inv_sigma;
                  const double rep_deriv = y_dbl < mu_dbl ? inv_sigma * inv(2 * exp(-scaled_diff) - 1) : inv_sigma;
                  if (y_dbl < mu_dbl) {
                        ccdf_log += log1m(0.5 * exp(scaled_diff));
                  } else {
                        ccdf_log += LOG_HALF - scaled_diff;
                  }
                  if constexpr (y_has_vars) y_o.take_the_partial(n, -rep_deriv);
                  if constexpr (mu_has_vars) mu_o.take_the_partial(n, rep_deriv);
                  if constexpr (sigma_has_vars) sigma_o.take_the_partial(n, rep_deriv * scaled_diff);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
