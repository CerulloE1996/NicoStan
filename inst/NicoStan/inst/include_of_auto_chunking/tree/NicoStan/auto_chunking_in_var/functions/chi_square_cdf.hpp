#pragma once
//// chi_square_cdf, chunk by chunk (the cdf design: two passes over the chunks, as dirichlet_lpdf; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/chi_square_cdf.hpp (its stock body), in
//// its order. Pass 1, chunk by chunk: Stan's checks, its return for a y at 0, the product cdf and each row's partial
//// before cdf (Stan's partials[n] += / -= ...) into the store of the evaluation made once, with Stan's gamma_vec and
//// digamma_vec of a row worked out in that row (one number for a nu of size 1) instead of Stan's containers; pass 2,
//// chunk by chunk: each row's partial times cdf, Stan's last loops. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/chi_square_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> chi_square_cdf_by_chunks(const T_y& y,
                                                         const T_dof& nu) {

      using stan::math::digamma;
      using stan::math::gamma_p;
      using stan::math::grad_reg_inc_gamma;
      using stan::math::tgamma;
      using std::exp;
      using std::pow;
      static constexpr const char* function = "chi_square_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu);
      const long R = static_cast<long>(stan::math::max_size(y, nu));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1: y, nu)
      operand_run_by_chunks o[2] = {operand_of(y, R), operand_of(nu, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      //// (Stan's gamma_vec and digamma_vec of a nu of size 1: one number each, made once when nu passes Stan's check)
      //// (scalar or column chosen at compile time, as stock's VectorBuilder size is: no test for each row)
      // const bool nu_is_a_number = !nu_o.is_a_column;
      constexpr bool nu_is_a_number = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      const bool nu_number_checks = std::isfinite(nu_o.number) && nu_o.number > 0;
      const double gamma_once = (nu_has_vars && nu_is_a_number && nu_number_checks) ? tgamma(nu_o.number * 0.5) : 0.0;
      const double digamma_once
          = (nu_has_vars && nu_is_a_number && nu_number_checks) ? digamma(nu_o.number * 0.5) : 0.0;
      //// (pass 1, chunk by chunk)
      double cdf = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(nu_o, nu, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double nu_dbl = nu_o.value(n);
                  //// (Stan's checks: y not NaN; y nonnegative; nu positive finite. Stan's first loop: a y at 0 returns
                  ////  0)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && y_dbl >= 0 && std::isfinite(nu_dbl)
                      && nu_dbl > 0;
                  a_y_is_zero = a_y_is_zero || y_dbl == 0;
                  double partial_y = 0.0;
                  double partial_nu = 0.0;
                  //// (a y at +infinity: Stan's continue, its partials 0)
                  if (every_row_checks && !a_y_is_zero && !(y_dbl == stan::math::INFTY)) {
                        const double alpha_dbl = nu_dbl * 0.5;
                        const double beta_dbl = 0.5;
                        const double Pn = gamma_p(alpha_dbl, beta_dbl * y_dbl);
                        cdf *= Pn;
                        if constexpr (y_has_vars) {
                              partial_y = beta_dbl * exp(-beta_dbl * y_dbl) * pow(beta_dbl * y_dbl, alpha_dbl - 1)
                                  / tgamma(alpha_dbl) / Pn;
                        }
                        if constexpr (nu_has_vars) {
                              const double gamma_n = nu_is_a_number ? gamma_once : tgamma(alpha_dbl);
                              const double digamma_n = nu_is_a_number ? digamma_once : digamma(alpha_dbl);
                              partial_nu = -(0.5 * grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_n, digamma_n)
                                             / Pn);
                        }
                  }
                  if constexpr (y_has_vars) y_o.take_the_partial(n, partial_y);
                  if constexpr (nu_has_vars) nu_o.take_the_partial(n, partial_nu);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
      }
      if (a_y_is_zero) {
            //// (Stan's explicit return for a y at 0: 0, its gradient 0)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials[n] *= cdf, for each operand of vars)
      for (int k = 0; k < 2; k++) {
            operand_run_by_chunks& ok = o[k];
            if (!ok.has_vars) continue;
            //// (a column's partials times cdf in the reverse, through its factor: no second pass over the store)
            ok.multiply_every_partial_by(cdf);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
