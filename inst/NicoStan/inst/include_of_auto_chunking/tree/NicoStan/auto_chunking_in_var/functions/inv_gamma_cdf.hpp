#pragma once
//// inv_gamma_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/inv_gamma_cdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows, so the forward runs
//// two passes of the chunks (as dirichlet_lpdf): pass 1 Stan's checks, P = prod Pn and each row's dPn / Pn; pass 2 each
//// row's partial times P, as Stan's own last loops. The one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_gamma_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> inv_gamma_cdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_scale& beta) {

      using stan::math::digamma;
      using stan::math::gamma_q;
      using stan::math::grad_reg_inc_gamma;
      using stan::math::tgamma;
      using std::exp;
      using std::pow;
      static constexpr const char* function = "inv_gamma_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale Parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's gamma_vec and digamma_vec of a scalar alpha: one value, made once)
      const bool alpha_is_a_good_scalar = !alpha_o.is_a_column && std::isfinite(alpha_o.number) && alpha_o.number > 0;
      const double gamma_of_the_scalar_alpha = (alpha_has_vars && alpha_is_a_good_scalar) ? tgamma(alpha_o.number) : 0.0;
      const double digamma_of_the_scalar_alpha
          = (alpha_has_vars && alpha_is_a_good_scalar) ? digamma(alpha_o.number) : 0.0;
      //// (pass 1, chunk by chunk: Stan's checks, P *= Pn in Stan's row order, and each row's dPn / Pn)
      double P = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  //// (Stan's checks: alpha, beta positive finite; y nonnegative; then any y == 0 returns 0)
                  const bool row_checks = std::isfinite(alpha_dbl) && alpha_dbl > 0 && std::isfinite(beta_dbl)
                      && beta_dbl > 0 && y_dbl >= 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_zero = a_y_is_zero || y_dbl == 0;
                  //// (Stan: a y of INFTY is skipped, its partials 0; a row that fails, or y == 0, ends the call below)
                  if (!row_checks || y_dbl == 0 || y_dbl == stan::math::INFTY) {
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, 0.0);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double y_inv_dbl = 1.0 / y_dbl;
                  const double Pn = gamma_q(alpha_dbl, beta_dbl * y_inv_dbl);
                  P *= Pn;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, beta_dbl * y_inv_dbl * y_inv_dbl * exp(-beta_dbl * y_inv_dbl)
                                                    * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1) / tgamma(alpha_dbl) / Pn);
                  }
                  if constexpr (alpha_has_vars) {
                        const double gamma_n = alpha_o.is_a_column ? tgamma(alpha_dbl) : gamma_of_the_scalar_alpha;
                        const double digamma_n = alpha_o.is_a_column ? digamma(alpha_dbl) : digamma_of_the_scalar_alpha;
                        alpha_o.take_the_partial(i, grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_inv_dbl, gamma_n, digamma_n)
                                                        / Pn);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -y_inv_dbl * exp(-beta_dbl * y_inv_dbl)
                                                       * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1) / tgamma(alpha_dbl)
                                                       / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(beta));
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
      //       for (int k = 0; k < 3; k++) {
      //             operand_run_by_chunks& ok = o[k];
      //             if (!ok.has_vars || !ok.is_a_column) continue;
      //             for (long i = s; i < e; i++) ok.partials[i] *= P;
      //       }
      // }
      // for (int k = 0; k < 3; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= P;
      // }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
