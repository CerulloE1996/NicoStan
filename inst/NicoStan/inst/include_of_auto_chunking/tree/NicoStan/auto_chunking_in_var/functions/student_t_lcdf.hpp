#pragma once
//// student_t_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/student_t_lcdf.hpp, its own lines and order for each row (t, q, r, J, the
//// incomplete beta of its two branches, log(Pn) and the row's partials through grad_reg_inc_beta), Stan's explicit
//// results for extreme values kept (a y of minus infinity: minus infinity, no gradient; a y of plus infinity: the row
//// left out), written into the store of the evaluation made once instead of Stan's partials and its digamma vectors
//// (digamma(nu / 2), digamma(nu / 2 + 1 / 2) of each row, once for a scalar nu). The forward runs chunk by chunk, the
//// chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lcdf_by_chunks(const T_y& y,
                                                                          const T_dof& nu,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma) {

      using T_partials_return = double;
      using stan::math::beta;
      using stan::math::digamma;
      using stan::math::grad_reg_inc_beta;
      using stan::math::inc_beta;
      using std::log;
      using std::pow;
      static constexpr const char* function = "student_t_lcdf";
      const long R = static_cast<long>(stan::math::max_size(y, nu, mu, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (operands 0, 1, 2, 3: y, nu, mu, sigma)
      operand_run_by_chunks o[4] = {operand_of(y, R), operand_of(nu, R), operand_of(mu, R), operand_of(sigma, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& mu_o = o[2];
      operand_run_by_chunks& sigma_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's digammas: digamma(1 / 2) once; digamma(nu / 2) and digamma(1 / 2 + nu / 2) once for a scalar nu)
      T_partials_return digammaHalf = 0;
      T_partials_return digammaNu_of_a_scalar_nu = 0;
      T_partials_return digammaNuPlusHalf_of_a_scalar_nu = 0;
      //// (scalar or column chosen at compile time, as stock's VectorBuilder size is: no test for each row)
      constexpr bool nu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      if constexpr (nu_has_vars) {
            digammaHalf = digamma(0.5);
            // if (!nu_o.is_a_column) {
            if constexpr (nu_is_a_scalar) {
                  digammaNu_of_a_scalar_nu = digamma(0.5 * nu_o.number);
                  digammaNuPlusHalf_of_a_scalar_nu = digamma(0.5 + 0.5 * nu_o.number);
            }
      }
      T_partials_return P(0.0);
      bool every_row_checks = true;
      bool a_y_is_minus_infinity = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(nu_o, nu, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const T_partials_return y_dbl = y_o.value(n);
                  const T_partials_return nu_dbl = nu_o.value(n);
                  const T_partials_return mu_dbl = mu_o.value(n);
                  const T_partials_return sigma_dbl = sigma_o.value(n);
                  //// (Stan's checks: y not nan, nu positive finite, mu finite, sigma positive finite; a row that fails
                  ////  one is not run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_dbl) || !(nu_dbl > 0) || !std::isfinite(nu_dbl) || !std::isfinite(mu_dbl)
                      || !(sigma_dbl > 0) || !std::isfinite(sigma_dbl)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's explicit results for extreme values)
                  if (y_dbl == stan::math::NEGATIVE_INFTY) {
                        a_y_is_minus_infinity = true;
                        continue;
                  }
                  if (y_dbl == stan::math::INFTY) {
                        //// (a row Stan leaves out: its partial is Stan's zero in each column of vars)
                        for (int k = 0; k < 4; k++) {
                              if (o[k].has_vars && o[k].is_a_column) o[k].partials[n] = 0.0;
                        }
                        continue;
                  }

                  const T_partials_return sigma_inv = 1.0 / sigma_dbl;
                  const T_partials_return t = (y_dbl - mu_dbl) * sigma_inv;
                  const T_partials_return q = nu_dbl / (t * t);
                  const T_partials_return r = 1.0 / (1.0 + q);
                  const T_partials_return J = 2 * r * r * q / t;
                  const T_partials_return betaNuHalf = beta(0.5, 0.5 * nu_dbl);
                  T_partials_return zJacobian = t > 0 ? -0.5 : 0.5;

                  if (q < 2) {
                        T_partials_return z = inc_beta(0.5 * nu_dbl, (T_partials_return)0.5, 1.0 - r);
                        const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
                        const T_partials_return d_ibeta = pow(r, -0.5) * pow(1.0 - r, 0.5 * nu_dbl - 1) / betaNuHalf;

                        P += log(Pn);

                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, -zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (nu_has_vars) {
                              T_partials_return g1 = 0;
                              T_partials_return g2 = 0;
                              // const T_partials_return digammaNu
                              //     = nu_o.is_a_column ? digamma(0.5 * nu_dbl) : digammaNu_of_a_scalar_nu;
                              // const T_partials_return digammaNuPlusHalf
                              //     = nu_o.is_a_column ? digamma(0.5 + 0.5 * nu_dbl) : digammaNuPlusHalf_of_a_scalar_nu;
                              const T_partials_return digammaNu
                                  = nu_is_a_scalar ? digammaNu_of_a_scalar_nu : digamma(0.5 * nu_dbl);
                              const T_partials_return digammaNuPlusHalf
                                  = nu_is_a_scalar ? digammaNuPlusHalf_of_a_scalar_nu : digamma(0.5 + 0.5 * nu_dbl);
                              grad_reg_inc_beta(g1, g2, 0.5 * nu_dbl, (T_partials_return)0.5, 1.0 - r, digammaNu,
                                                digammaHalf, digammaNuPlusHalf, betaNuHalf);
                              nu_o.take_the_partial(n, zJacobian * (d_ibeta * (r / t) * (r / t) + 0.5 * g1) / Pn);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(n, zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(n, zJacobian * d_ibeta * J * sigma_inv * t / Pn);
                        }
                  } else {
                        T_partials_return z = 1.0 - inc_beta((T_partials_return)0.5, 0.5 * nu_dbl, r);
                        zJacobian *= -1;

                        const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;

                        T_partials_return d_ibeta = pow(1.0 - r, 0.5 * nu_dbl - 1) * pow(r, -0.5) / betaNuHalf;

                        P += log(Pn);

                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (nu_has_vars) {
                              T_partials_return g1 = 0;
                              T_partials_return g2 = 0;
                              // const T_partials_return digammaNu
                              //     = nu_o.is_a_column ? digamma(0.5 * nu_dbl) : digammaNu_of_a_scalar_nu;
                              // const T_partials_return digammaNuPlusHalf
                              //     = nu_o.is_a_column ? digamma(0.5 + 0.5 * nu_dbl) : digammaNuPlusHalf_of_a_scalar_nu;
                              const T_partials_return digammaNu
                                  = nu_is_a_scalar ? digammaNu_of_a_scalar_nu : digamma(0.5 * nu_dbl);
                              const T_partials_return digammaNuPlusHalf
                                  = nu_is_a_scalar ? digammaNuPlusHalf_of_a_scalar_nu : digamma(0.5 + 0.5 * nu_dbl);
                              grad_reg_inc_beta(g1, g2, (T_partials_return)0.5, 0.5 * nu_dbl, r, digammaHalf, digammaNu,
                                                digammaNuPlusHalf, betaNuHalf);
                              nu_o.take_the_partial(n, zJacobian * (-d_ibeta * (r / t) * (r / t) + 0.5 * g2) / Pn);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(n, -zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(n, -zJacobian * d_ibeta * J * sigma_inv * t / Pn);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_minus_infinity) {
            //// (Stan's explicit result: minus infinity, its gradient zero)
            return stan::math::var(stan::math::negative_infinity());
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
