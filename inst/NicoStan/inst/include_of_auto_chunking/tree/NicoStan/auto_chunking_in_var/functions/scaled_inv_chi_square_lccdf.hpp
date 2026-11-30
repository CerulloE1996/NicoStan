#pragma once
//// scaled_inv_chi_square_lccdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/scaled_inv_chi_square_lccdf.hpp, line
//// for line and in its order (half_nu, half_s2_overx, half_nu_s2_overx, Pn = gamma_p(half_nu, half_nu_s2_overx),
//// gamma_p_deriv; the log ccdf sum(log Pn) and its partials), written into the store of the evaluation made once
//// instead of the containers Stan makes. The forward runs the value and each row's partials chunk by chunk; the one
//// node's reverse adds the adjoint times the partials chunk by chunk. A scalar nu's tgamma and digamma are taken once,
//// as Stan takes them once for each element of nu. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lccdf_by_chunks(const T_y& y,
                                                                                const T_dof& nu,
                                                                                const T_scale& s) {

      static constexpr const char* function = "scaled_inv_chi_square_lccdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu,
                                         "Scale parameter", s);
      const long R = static_cast<long>(stan::math::max_size(y, nu, s));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_scale>());
      //// (operands 0, 1, 2: y, nu, s)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(nu, R), operand_of(s, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& s_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool s_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a scalar nu's tgamma and digamma of half nu, taken once)
      //// (scalar or column chosen at compile time, as stock's VectorBuilder size is: no test for each row)
      constexpr bool nu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      // const double gamma_of_a_scalar
      //     = (nu_o.is_a_column || !nu_has_vars || !(std::isfinite(nu_o.number) && nu_o.number > 0)) ? 0.0 : stan::math::tgamma(0.5 * nu_o.number);
      // const double digamma_of_a_scalar
      //     = (nu_o.is_a_column || !nu_has_vars || !(std::isfinite(nu_o.number) && nu_o.number > 0)) ? 0.0 : stan::math::digamma(0.5 * nu_o.number);
      const double gamma_of_a_scalar
          = (!nu_is_a_scalar || !nu_has_vars || !(std::isfinite(nu_o.number) && nu_o.number > 0)) ? 0.0 : stan::math::tgamma(0.5 * nu_o.number);
      const double digamma_of_a_scalar
          = (!nu_is_a_scalar || !nu_has_vars || !(std::isfinite(nu_o.number) && nu_o.number > 0)) ? 0.0 : stan::math::digamma(0.5 * nu_o.number);
      double P = 0.0;
      bool every_row_checks = true;
      //// (Stan's early returns: a y equal to 0 gives 0, else an infinite y gives negative infinity, no gradient)
      bool a_y_equal_to_0 = false;
      bool an_infinite_y = false;
      for (long c = 0; c < R; c += rows_of_a_chunk) {
            const long n = std::min(R - c, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, c, n);
            fill_the_rows_of(nu_o, nu, c, n);
            fill_the_rows_of(s_o, s, c, n);
            for (long i = c; i < c + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double nu_dbl = nu_o.value(i);
                  const double s_dbl = s_o.value(i);
                  //// (Stan's checks: y nonnegative; nu, s positive finite)
                  //// (a row out of bounds is not computed: Stan's checks throw Stan's message after the rows)
                  const bool row_checks = y_dbl >= 0 && std::isfinite(nu_dbl) && nu_dbl > 0 && std::isfinite(s_dbl)
                      && s_dbl > 0;
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  if (y_dbl == 0) {
                        a_y_equal_to_0 = true;
                        continue;
                  }
                  if (y_dbl == stan::math::INFTY) {
                        an_infinite_y = true;
                        continue;
                  }
                  //// (Stan's own values, row n)
                  const double y_inv_dbl = 1.0 / y_dbl;
                  const double half_nu_dbl = 0.5 * nu_dbl;
                  const double half_s2_overx_dbl = 0.5 * s_dbl * s_dbl * y_inv_dbl;
                  const double half_nu_s2_overx_dbl = 2.0 * half_nu_dbl * half_s2_overx_dbl;
                  const double Pn = stan::math::gamma_p(half_nu_dbl, half_nu_s2_overx_dbl);
                  const double gamma_p_deriv = std::exp(-half_nu_s2_overx_dbl)
                                               * std::pow(half_nu_s2_overx_dbl, half_nu_dbl - 1)
                                               / stan::math::tgamma(half_nu_dbl);
                  P += std::log(Pn);
                  //// (Stan's partials, row n)
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -(half_nu_s2_overx_dbl * y_inv_dbl * gamma_p_deriv / Pn));
                  }
                  if constexpr (nu_has_vars) {
                        // const double gamma_n
                        //     = nu_o.is_a_column ? stan::math::tgamma(half_nu_dbl) : gamma_of_a_scalar;
                        // const double digamma_n
                        //     = nu_o.is_a_column ? stan::math::digamma(half_nu_dbl) : digamma_of_a_scalar;
                        const double gamma_n
                            = nu_is_a_scalar ? gamma_of_a_scalar : stan::math::tgamma(half_nu_dbl);
                        const double digamma_n
                            = nu_is_a_scalar ? digamma_of_a_scalar : stan::math::digamma(half_nu_dbl);
                        nu_o.take_the_partial(i, -((0.5
                                                        * stan::math::grad_reg_inc_gamma(half_nu_dbl,
                                                                                         half_nu_s2_overx_dbl,
                                                                                         gamma_n, digamma_n)
                                                    - half_s2_overx_dbl * gamma_p_deriv)
                                                   / Pn));
                  }
                  if constexpr (s_has_vars) {
                        s_o.take_the_partial(i, 2.0 * half_nu_dbl * s_dbl * y_inv_dbl * gamma_p_deriv / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(s));
      }
      if (a_y_equal_to_0) {
            return stan::math::var(0.0);
      }
      if (an_infinite_y) {
            return stan::math::var(stan::math::negative_infinity());
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
