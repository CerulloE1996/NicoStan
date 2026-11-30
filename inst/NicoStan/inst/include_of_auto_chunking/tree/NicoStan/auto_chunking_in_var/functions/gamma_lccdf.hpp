#pragma once
//// gamma_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gamma_lccdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes (its gamma_vec and digamma_vec of size(alpha) too).
//// The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times
//// the partials chunk by chunk. Stan's early returns: a y of 0 anywhere returns 0 with every partial zero; the first y
//// of infinity returns negative infinity with the partials of the rows before it. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gamma_lccdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/tgamma.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_y, T_shape, T_inv_scale> gamma_lccdf_by_chunks(const T_y& y,
                                                                     const T_shape& alpha,
                                                                     const T_inv_scale& beta) {

      using std::exp;
      using std::log;
      using std::pow;
      static constexpr const char* function = "gamma_lccdf";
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
      //// (a scalar alpha: Stan's gamma_vec[0] = tgamma(alpha), digamma_vec[0] = digamma(alpha) once; a column: each
      ////  row's own, the same numbers Stan's vectors hold)
      //// (scalar or column chosen at compile time, as stock's VectorBuilder size is: no test for each row)
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      // const double gamma_of_a_scalar = (alpha_has_vars && !alpha_o.is_a_column) ? stan::math::tgamma(alpha_o.number)
      //                                                                           : 0.0;
      // const double digamma_of_a_scalar = (alpha_has_vars && !alpha_o.is_a_column) ? stan::math::digamma(alpha_o.number)
      //                                                                             : 0.0;
      const double gamma_of_a_scalar = (alpha_has_vars && alpha_is_a_scalar) ? stan::math::tgamma(alpha_o.number)
                                                                             : 0.0;
      const double digamma_of_a_scalar = (alpha_has_vars && alpha_is_a_scalar) ? stan::math::digamma(alpha_o.number)
                                                                               : 0.0;
      //// (Stan's value, the sum of log(Pn), Pn = gamma_q(alpha, beta y), and partials: d/dy = -beta exp(-beta y)
      ////  (beta y)^(alpha - 1) / tgamma(alpha) / Pn, d/dalpha = grad_reg_inc_gamma(alpha, beta y, tgamma(alpha),
      ////  digamma(alpha)) / Pn, d/dbeta = -y exp(-beta y) (beta y)^(alpha - 1) / tgamma(alpha) / Pn)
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
                  const double Pn = stan::math::gamma_q(alpha_dbl, beta_dbl * y_dbl);
                  P += log(Pn);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -(beta_dbl * exp(-beta_dbl * y_dbl) * pow(beta_dbl * y_dbl, alpha_dbl - 1)
                                                  / stan::math::tgamma(alpha_dbl) / Pn));
                  }
                  if constexpr (alpha_has_vars) {
                        // const double gamma_n = alpha_o.is_a_column ? stan::math::tgamma(alpha_dbl) : gamma_of_a_scalar;
                        // const double digamma_n
                        //     = alpha_o.is_a_column ? stan::math::digamma(alpha_dbl) : digamma_of_a_scalar;
                        const double gamma_n = alpha_is_a_scalar ? gamma_of_a_scalar : stan::math::tgamma(alpha_dbl);
                        const double digamma_n
                            = alpha_is_a_scalar ? digamma_of_a_scalar : stan::math::digamma(alpha_dbl);
                        alpha_o.take_the_partial(
                            i, stan::math::grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_n, digamma_n) / Pn);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -(y_dbl * exp(-beta_dbl * y_dbl) * pow(beta_dbl * y_dbl, alpha_dbl - 1)
                                                     / stan::math::tgamma(alpha_dbl) / Pn));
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
            //// (Stan's explicit return: ops_partials.build(0.0), every partial zero)
            return stan::math::var(0.0);
      }
      //// (the first y of infinity: Stan's ops_partials.build(negative_infinity()) with the partials of the rows before
      ////  it)
      const double ccdf_log = an_infinite_y_was_read ? stan::math::negative_infinity() : P;
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
