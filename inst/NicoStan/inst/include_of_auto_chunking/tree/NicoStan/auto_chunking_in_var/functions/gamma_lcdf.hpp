#pragma once
//// gamma_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gamma_lcdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Stan's early returns: a y
//// of 0 anywhere returns negative infinity with every partial zero; the first y of infinity returns 0 with the
//// partials of the rows before it. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gamma_lcdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_lower_inc_gamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_y, T_shape, T_inv_scale> gamma_lcdf_by_chunks(const T_y& y,
                                                                    const T_shape& alpha,
                                                                    const T_inv_scale& beta) {

      using std::exp;
      using std::log;
      static constexpr const char* function = "gamma_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (Stan's value, the sum of log(Pn), Pn = gamma_p(alpha, beta y), and partials: d = exp(-beta y + (alpha - 1)
      ////  (log beta + log y) - lgamma(alpha) - log Pn), d/dy = beta d, d/dbeta = y d, d/dalpha =
      ////  grad_reg_lower_inc_gamma(alpha, beta y) / Pn)
      double P = 0.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      bool an_infinite_y_was_read = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  //// (Stan's checks: alpha, beta positive finite; y nonnegative)
                  every_row_checks = every_row_checks && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(beta_dbl) && beta_dbl > 0 && y_dbl >= 0;
                  if (y_dbl == 0) a_y_is_zero = true;
                  if (y_dbl == stan::math::INFTY) an_infinite_y_was_read = true;
                  if (y_dbl == 0 || an_infinite_y_was_read) {
                        //// (a y of 0: Stan returns before its loop; from the first y of infinity on: Stan has returned,
                        ////  so this row's partials are zero)
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, 0.0);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double log_y_dbl = log(y_dbl);
                  const double log_beta_dbl = log(beta_dbl);
                  const double beta_y_dbl = beta_dbl * y_dbl;
                  const double Pn = stan::math::gamma_p(alpha_dbl, beta_y_dbl);
                  const double log_Pn = log(Pn);
                  P += log_Pn;
                  if constexpr (y_has_vars || beta_has_vars) {
                        const double d_num = (-beta_y_dbl) + (alpha_dbl - 1) * (log_beta_dbl + log_y_dbl);
                        const double d_den = stan::math::lgamma(alpha_dbl) + log_Pn;
                        const double d = exp(d_num - d_den);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, beta_dbl * d);
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i, y_dbl * d);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, stan::math::grad_reg_lower_inc_gamma(alpha_dbl, beta_y_dbl) / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
      }
      if (a_y_is_zero) {
            //// (Stan's explicit return: ops_partials.build(negative_infinity()), every partial zero)
            return stan::math::var(stan::math::negative_infinity());
      }
      //// (the first y of infinity: Stan's ops_partials.build(0.0) with the partials of the rows before it)
      const double cdf_log = an_infinite_y_was_read ? 0.0 : P;
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
