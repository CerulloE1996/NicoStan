#pragma once
//// inv_chi_square_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/inv_chi_square_cdf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows,
//// so the forward runs two passes of the chunks (as dirichlet_lpdf): pass 1 Stan's checks, P = prod Pn and each row's
//// dPn / Pn; pass 2 each row's partial times P, as Stan's own last loops. The one node's reverse adds the adjoint times
//// the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_chi_square_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> inv_chi_square_cdf_by_chunks(const T_y& y,
                                                             const T_dof& nu) {

      using stan::math::digamma;
      using stan::math::gamma_q;
      using stan::math::grad_reg_inc_gamma;
      using stan::math::tgamma;
      using std::exp;
      using std::pow;
      static constexpr const char* function = "inv_chi_square_cdf";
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
      //// (Stan's gamma_vec and digamma_vec of a scalar nu: one value, made once)
      const bool nu_is_a_good_scalar = !nu_o.is_a_column && std::isfinite(nu_o.number) && nu_o.number > 0;
      const double gamma_of_the_scalar_nu = (nu_has_vars && nu_is_a_good_scalar) ? tgamma(0.5 * nu_o.number) : 0.0;
      const double digamma_of_the_scalar_nu = (nu_has_vars && nu_is_a_good_scalar) ? digamma(0.5 * nu_o.number) : 0.0;
      //// (pass 1, chunk by chunk: Stan's checks, P *= Pn in Stan's row order, and each row's dPn / Pn)
      double P = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(nu_o, nu, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double nu_dbl = nu_o.value(i);
                  //// (Stan's checks: nu positive finite; y nonnegative; then any y == 0 returns 0)
                  const bool row_checks = std::isfinite(nu_dbl) && nu_dbl > 0 && y_dbl >= 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_zero = a_y_is_zero || y_dbl == 0;
                  //// (Stan: a y of INFTY is skipped, its partials 0; a row that fails, or y == 0, ends the call below)
                  if (!row_checks || y_dbl == 0 || y_dbl == stan::math::INFTY) {
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (nu_has_vars) nu_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double y_inv_dbl = 1.0 / y_dbl;
                  const double Pn = gamma_q(0.5 * nu_dbl, 0.5 * y_inv_dbl);
                  P *= Pn;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, 0.5 * y_inv_dbl * y_inv_dbl * exp(-0.5 * y_inv_dbl)
                                                    * pow(0.5 * y_inv_dbl, 0.5 * nu_dbl - 1) / tgamma(0.5 * nu_dbl)
                                                    / Pn);
                  }
                  if constexpr (nu_has_vars) {
                        const double gamma_n = nu_o.is_a_column ? tgamma(0.5 * nu_dbl) : gamma_of_the_scalar_nu;
                        const double digamma_n = nu_o.is_a_column ? digamma(0.5 * nu_dbl) : digamma_of_the_scalar_nu;
                        nu_o.take_the_partial(i, 0.5 * grad_reg_inc_gamma(0.5 * nu_dbl, 0.5 * y_inv_dbl, gamma_n, digamma_n)
                                                     / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
      }
      if (a_y_is_zero) {
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials<k>[n] *= P; a scalar's sum once)
      //// (now the factor of the partials, applied in the reverse: no second pass over the store)
      times_every_partial(o, P);
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 2; k++) {
      //             operand_run_by_chunks& ok = o[k];
      //             if (!ok.has_vars || !ok.is_a_column) continue;
      //             for (long i = s; i < e; i++) ok.partials[i] *= P;
      //       }
      // }
      // for (int k = 0; k < 2; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= P;
      // }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
