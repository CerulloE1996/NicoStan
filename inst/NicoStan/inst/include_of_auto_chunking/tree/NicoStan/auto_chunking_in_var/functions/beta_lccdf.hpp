#pragma once
//// beta_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/beta_lccdf.hpp (its stock body), term for term and in its order, written
//// into the store of the evaluation made once. A sum over the rows: the forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_scale_succ, typename T_scale_fail>
stan::return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lccdf_by_chunks(const T_y& y,
                                                                          const T_scale_succ& alpha,
                                                                          const T_scale_fail& beta_param) {

      using stan::math::digamma;
      using stan::math::grad_reg_inc_beta;
      using stan::math::inc_beta;
      using stan::math::inv;
      using std::log;
      using std::pow;
      static constexpr const char* function = "beta_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "First shape parameter", alpha,
                                         "Second shape parameter", beta_param);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta_param));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale_succ>()
          + bytes_of_a_row_of<T_scale_fail>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(alpha, R), operand_of(beta_param, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_scale_succ>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale_fail>::value;
      constexpr bool shapes_have_vars = alpha_has_vars || beta_has_vars;
      //// (Stan's digamma_alpha, digamma_beta and digamma_sum: one value when the operands are numbers, one a row
      ////  otherwise)
      //// (scalar or column chosen at compile time, as stock's VectorBuilder sizes are: no test for each row)
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale_succ>>::value;
      constexpr bool beta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale_fail>>::value;
      // const double digamma_alpha_of_the_number
      //     = (shapes_have_vars && !alpha_o.is_a_column) ? digamma(alpha_o.number) : 0.0;
      // const double digamma_beta_of_the_number
      //     = (shapes_have_vars && !beta_o.is_a_column) ? digamma(beta_o.number) : 0.0;
      // const double digamma_sum_of_the_numbers = (shapes_have_vars && !alpha_o.is_a_column && !beta_o.is_a_column)
      //                                               ? digamma(alpha_o.number + beta_o.number)
      //                                               : 0.0;
      const double digamma_alpha_of_the_number
          = (shapes_have_vars && alpha_is_a_scalar) ? digamma(alpha_o.number) : 0.0;
      const double digamma_beta_of_the_number
          = (shapes_have_vars && beta_is_a_scalar) ? digamma(beta_o.number) : 0.0;
      const double digamma_sum_of_the_numbers = (shapes_have_vars && alpha_is_a_scalar && beta_is_a_scalar)
                                                    ? digamma(alpha_o.number + beta_o.number)
                                                    : 0.0;
      //// (chunk by chunk: Stan's checks, alpha and beta positive finite, y in [0, 1]; ccdf_log += log(Pn) with
      ////  Pn = 1 - inc_beta; and each row's partials, Stan's -= written as the partial's negative)
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta_param, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_dbl = y_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  if (!(std::isfinite(alpha_dbl) && alpha_dbl > 0 && std::isfinite(beta_dbl) && beta_dbl > 0 && y_dbl >= 0
                        && y_dbl <= 1)) {
                        every_row_checks = false;
                  }
                  if (!every_row_checks) continue;
                  const double betafunc_dbl = stan::math::beta(alpha_dbl, beta_dbl);
                  const double Pn = 1.0 - inc_beta(alpha_dbl, beta_dbl, y_dbl);
                  const double inv_Pn = inv(Pn);
                  ccdf_log += log(Pn);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(
                            i, -(pow(1 - y_dbl, beta_dbl - 1) * pow(y_dbl, alpha_dbl - 1) * inv_Pn / betafunc_dbl));
                  }
                  double g1 = 0;
                  double g2 = 0;
                  if constexpr (shapes_have_vars) {
                        // const double digamma_alpha = alpha_o.is_a_column ? digamma(alpha_dbl) : digamma_alpha_of_the_number;
                        // const double digamma_beta = beta_o.is_a_column ? digamma(beta_dbl) : digamma_beta_of_the_number;
                        // const double digamma_sum = (alpha_o.is_a_column || beta_o.is_a_column)
                        //                                ? digamma(alpha_dbl + beta_dbl)
                        //                                : digamma_sum_of_the_numbers;
                        const double digamma_alpha = alpha_is_a_scalar ? digamma_alpha_of_the_number : digamma(alpha_dbl);
                        const double digamma_beta = beta_is_a_scalar ? digamma_beta_of_the_number : digamma(beta_dbl);
                        const double digamma_sum = (alpha_is_a_scalar && beta_is_a_scalar)
                                                       ? digamma_sum_of_the_numbers
                                                       : digamma(alpha_dbl + beta_dbl);
                        grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl, digamma_alpha, digamma_beta, digamma_sum,
                                          betafunc_dbl);
                  }
                  if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, -(g1 * inv_Pn));
                  if constexpr (beta_has_vars) beta_o.take_the_partial(i, -(g2 * inv_Pn));
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "First shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Second shape parameter", stan::math::value_of(beta_param));
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0, 1);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
