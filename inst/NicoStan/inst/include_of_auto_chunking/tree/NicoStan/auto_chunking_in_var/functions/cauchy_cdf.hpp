#pragma once
//// cauchy_cdf, chunk by chunk (the cdf design: two passes over the chunks, as dirichlet_lpdf; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/cauchy_cdf.hpp (its stock body), in
//// its order. Pass 1, chunk by chunk: Stan's checks, its return for a y at -infinity, the product P and each row's
//// partial before P (Stan's partials[n] += ...) into the store of the evaluation made once; pass 2, chunk by chunk:
//// each row's partial times P, Stan's last loops. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cauchy_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> cauchy_cdf_by_chunks(const T_y& y,
                                                              const T_loc& mu,
                                                              const T_scale& sigma) {

      using stan::math::pi;
      using std::atan;
      static constexpr const char* function = "cauchy_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale Parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below
      ////  (kind 3), as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers,
      ////  which operand_of copies into the store for the reverse)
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
      //// (a column of kind 3 takes no partial in pass 1: the reverse works it out again, chunk by chunk, and multiplies
      ////  it by P through its factor; a scalar keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      //// (pass 1, chunk by chunk)
      double P = 1.0;
      bool every_row_checks = true;
      bool a_y_is_minus_infinity = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double mu_dbl = mu_o.value(n);
                  const double sigma_dbl = sigma_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite. Stan's first loop: a y at -infinity
                  ////  returns 0)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && std::isfinite(mu_dbl)
                      && std::isfinite(sigma_dbl) && sigma_dbl > 0;
                  a_y_is_minus_infinity = a_y_is_minus_infinity || y_dbl == stan::math::NEGATIVE_INFTY;
                  double partial_y = 0.0;
                  double partial_mu = 0.0;
                  double partial_sigma = 0.0;
                  //// (a y at +infinity: Stan's continue, its partials 0)
                  if (every_row_checks && !a_y_is_minus_infinity && !(y_dbl == stan::math::INFTY)) {
                        const double sigma_inv_dbl = 1.0 / sigma_dbl;
                        const double z = (y_dbl - mu_dbl) * sigma_inv_dbl;
                        const double Pn = atan(z) / pi() + 0.5;
                        P *= Pn;
                        if (y_takes_it_here) partial_y = sigma_inv_dbl / (pi() * (1.0 + z * z) * Pn);
                        if (mu_takes_it_here) partial_mu = -sigma_inv_dbl / (pi() * (1.0 + z * z) * Pn);
                        if (sigma_takes_it_here) partial_sigma = -z * sigma_inv_dbl / (pi() * (1.0 + z * z) * Pn);
                  }
                  if (y_takes_it_here) y_o.take_the_partial(n, partial_y);
                  if (mu_takes_it_here) mu_o.take_the_partial(n, partial_mu);
                  if (sigma_takes_it_here) sigma_o.take_the_partial(n, partial_sigma);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_minus_infinity) {
            //// (Stan's explicit return for a y at -infinity: 0, its gradient 0)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials[n] *= P, for each operand of vars)
      for (int k = 0; k < 3; k++) {
            operand_run_by_chunks& ok = o[k];
            if (!ok.has_vars) continue;
            //// (a column's partials times P in the reverse, through its factor: no second pass over the store)
            ok.multiply_every_partial_by(P);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of cauchy_cdf before P, as pass 1 above takes them, worked out once an element for every
            ////  column asked for: sigma_inv / (pi (1 + z z) Pn) for y, -sigma_inv / (pi (1 + z z) Pn) for mu,
            ////  -z sigma_inv / (pi (1 + z z) Pn) for sigma, with z, Pn and the denominator shared; 0 for a y at
            ////  +infinity; P is each column's factor_of_the_partials, applied by the reverse; the operands' values read
            ////  from their own records in the store, nothing captured)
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
                        const double y_dbl = y_r.value(n);
                        if (y_dbl == stan::math::INFTY) {
                              if (y_room != nullptr) y_room[n - s] = 0.0;
                              if (mu_room != nullptr) mu_room[n - s] = 0.0;
                              if (sigma_room != nullptr) sigma_room[n - s] = 0.0;
                              continue;
                        }
                        const double mu_dbl = mu_r.value(n);
                        const double sigma_dbl = sigma_r.value(n);
                        const double sigma_inv_dbl = 1.0 / sigma_dbl;
                        const double z = (y_dbl - mu_dbl) * sigma_inv_dbl;
                        const double Pn = std::atan(z) / stan::math::pi() + 0.5;
                        const double denominator = stan::math::pi() * (1.0 + z * z) * Pn;
                        if (y_room != nullptr) y_room[n - s] = sigma_inv_dbl / denominator;
                        if (mu_room != nullptr) mu_room[n - s] = -sigma_inv_dbl / denominator;
                        if (sigma_room != nullptr) sigma_room[n - s] = -z * sigma_inv_dbl / denominator;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(P,
                                                                                                                                    o,
                                                                                                                                    R,
                                                                                                                                    rows_of_a_chunk,
                                                                                                                                    partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
