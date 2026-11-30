#pragma once
//// cauchy_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/cauchy_lcdf.hpp (its stock body), in its order, written into the store of
//// the evaluation made once. The forward runs the value and each row's partials chunk by chunk; the one node's reverse
//// adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cauchy_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> cauchy_lcdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma) {

      using stan::math::atan;
      using stan::math::log;
      using stan::math::pi;
      static constexpr const char* function = "cauchy_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale Parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, mu, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      double cdf_log = 0.0;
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
                  const double sigma_inv_dbl = 1.0 / sigma_dbl;
                  const double z = (y_dbl - mu_dbl) * sigma_inv_dbl;
                  const double Pn = atan(z) / pi() + 0.5;
                  cdf_log += log(Pn);
                  const double rep_deriv = 1.0 / (pi() * Pn * (z * z * sigma_dbl + sigma_dbl));
                  if constexpr (y_has_vars) {
                        if (!(y_o.is_a_column && kind_of_the_partials == 3)) y_o.take_the_partial(n, rep_deriv);
                  }
                  if constexpr (mu_has_vars) {
                        if (!(mu_o.is_a_column && kind_of_the_partials == 3)) mu_o.take_the_partial(n, -rep_deriv);
                  }
                  if constexpr (sigma_has_vars) {
                        if (!(sigma_o.is_a_column && kind_of_the_partials == 3)) sigma_o.take_the_partial(n, -(rep_deriv * z));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of cauchy_lcdf, as the element loop above takes them: rep_deriv for y, -rep_deriv for mu,
            ////  -rep_deriv z for sigma, with sigma_inv = 1 / sigma, z = (y - mu) sigma_inv, Pn = atan(z) / pi + 0.5 and
            ////  rep_deriv = 1 / (pi Pn (z z sigma + sigma)) shared (prim/prob/cauchy_lcdf.hpp :71-85); the operands'
            ////  values from their own records, nothing captured)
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
                  for (long n = s; n < s + m; n++) {
                        const double sigma_dbl = sigma_r.value(n);
                        const double sigma_inv_dbl = 1.0 / sigma_dbl;
                        const double z = (y_r.value(n) - mu_r.value(n)) * sigma_inv_dbl;
                        const double Pn = atan(z) / pi() + 0.5;
                        const double rep_deriv = 1.0 / (pi() * Pn * (z * z * sigma_dbl + sigma_dbl));
                        if (y_room != nullptr) y_room[n - s] = rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = -rep_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = -(rep_deriv * z);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
