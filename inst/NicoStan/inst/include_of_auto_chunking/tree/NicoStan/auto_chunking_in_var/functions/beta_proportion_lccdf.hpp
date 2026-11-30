#pragma once
//// beta_proportion_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_proportion_lccdf.hpp (its stock body), term for term and in
//// its order, written into the store of the evaluation made once. A sum over the rows: the forward runs the value and
//// each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_proportion_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_prec>
stan::return_type_t<T_y, T_loc, T_prec> beta_proportion_lccdf_by_chunks(const T_y& y,
                                                                        const T_loc& mu,
                                                                        const T_prec& kappa) {

      using stan::math::digamma;
      using stan::math::grad_reg_inc_beta;
      using stan::math::inc_beta;
      using stan::math::inv;
      using std::log;
      using std::pow;
      static constexpr const char* function = "beta_proportion_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Precision parameter", kappa);
      const long R = static_cast<long>(stan::math::max_size(y, mu, kappa));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_prec>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, mu, kappa)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(mu, R), operand_of(kappa, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& kappa_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool kappa_has_vars = !stan::is_constant_all<T_prec>::value;
      constexpr bool mu_kappa_have_vars = mu_has_vars || kappa_has_vars;
      //// (Stan's digamma_mukappa, digamma_kappa_mukappa and digamma_kappa: one value when the operands are numbers,
      ////  one a row otherwise)
      //// (scalar or column chosen at compile time, as stock's VectorBuilder sizes are: no test for each row)
      // const bool mu_kappa_numbers = !mu_o.is_a_column && !kappa_o.is_a_column;
      constexpr bool kappa_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prec>>::value;
      constexpr bool mu_kappa_numbers = stan::is_stan_scalar<std::decay_t<T_loc>>::value && kappa_is_a_scalar;
      const double digamma_mukappa_of_the_numbers
          = (mu_kappa_have_vars && mu_kappa_numbers) ? digamma(mu_o.number * kappa_o.number) : 0.0;
      const double digamma_kappa_mukappa_of_the_numbers
          = (mu_kappa_have_vars && mu_kappa_numbers) ? digamma(kappa_o.number - mu_o.number * kappa_o.number) : 0.0;
      // const double digamma_kappa_of_the_number
      //     = (mu_kappa_have_vars && !kappa_o.is_a_column) ? digamma(kappa_o.number) : 0.0;
      const double digamma_kappa_of_the_number
          = (mu_kappa_have_vars && kappa_is_a_scalar) ? digamma(kappa_o.number) : 0.0;
      //// (chunk by chunk: Stan's checks, mu in (0, 1), kappa positive finite, y in [0, 1]; ccdf_log += log(Pn) with
      ////  Pn = 1 - inc_beta; and each row's partials, Stan's -= written as the partial's negative)
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double kappa_dbl = kappa_o.value(i);
                  if (!(mu_dbl > 0 && mu_dbl < 1.0 && std::isfinite(kappa_dbl) && kappa_dbl > 0 && y_dbl >= 0.0
                        && y_dbl <= 1.0)) {
                        every_row_checks = false;
                  }
                  if (!every_row_checks) continue;
                  const double mukappa_dbl = mu_dbl * kappa_dbl;
                  const double kappa_mukappa_dbl = kappa_dbl - mukappa_dbl;
                  const double betafunc_dbl = stan::math::beta(mukappa_dbl, kappa_mukappa_dbl);
                  const double Pn = 1 - inc_beta(mukappa_dbl, kappa_mukappa_dbl, y_dbl);
                  ccdf_log += log(Pn);
                  const double inv_Pn = inv(Pn);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -(pow(1 - y_dbl, kappa_mukappa_dbl - 1) * pow(y_dbl, mukappa_dbl - 1)
                                                  * inv_Pn / betafunc_dbl));
                  }
                  double g1 = 0;
                  double g2 = 0;
                  if constexpr (mu_kappa_have_vars) {
                        const double digamma_mukappa
                            = mu_kappa_numbers ? digamma_mukappa_of_the_numbers : digamma(mukappa_dbl);
                        const double digamma_kappa_mukappa
                            = mu_kappa_numbers ? digamma_kappa_mukappa_of_the_numbers : digamma(kappa_mukappa_dbl);
                        // const double digamma_kappa = kappa_o.is_a_column ? digamma(kappa_dbl) : digamma_kappa_of_the_number;
                        const double digamma_kappa = kappa_is_a_scalar ? digamma_kappa_of_the_number : digamma(kappa_dbl);
                        grad_reg_inc_beta(g1, g2, mukappa_dbl, kappa_mukappa_dbl, y_dbl, digamma_mukappa,
                                          digamma_kappa_mukappa, digamma_kappa, betafunc_dbl);
                  }
                  if constexpr (mu_has_vars) mu_o.take_the_partial(i, -(kappa_dbl * (g1 - g2) * inv_Pn));
                  if constexpr (kappa_has_vars) {
                        kappa_o.take_the_partial(i, -((g1 * mu_dbl + g2 * (1 - mu_dbl)) * inv_Pn));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_less(function, "Location parameter", stan::math::value_of(mu), 1.0);
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(kappa));
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0.0, 1.0);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
