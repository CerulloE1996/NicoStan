#pragma once
//// beta_neg_binomial_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_neg_binomial_lccdf.hpp (its stock body), in its order,
//// written into the store of the evaluation made once. A sum over the rows: two passes of the chunks, as Stan's own
//// loops, (1) Stan's checks of the whole operands and its any(n < 0), before any maths (Stan's hypergeometric maths can
//// throw its own error), (2) the value and each row's partials; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Stan's return of negative infinity at the first row with n = the largest int keeps the
//// partials of the rows before it: the node then reads those rows only. The integer data n is read in place, never
//// stored. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_neg_binomial_lccdf_declared.hpp>
#include <limits>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_r, typename T_alpha, typename T_beta>
stan::return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_lccdf_by_chunks(const T_n& n,
                                                                            const T_r& r,
                                                                            const T_alpha& alpha,
                                                                            const T_beta& beta,
                                                                            const double precision,
                                                                            const int max_steps) {

      using stan::is_constant;
      using stan::is_constant_all;
      using stan::math::digamma;
      using stan::math::grad_F32;
      using stan::math::hypergeometric_3F2;
      using stan::math::lbeta;
      using stan::math::lgamma;
      static constexpr const char* function = "beta_neg_binomial_lccdf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Number of successes parameter", r,
                                         "Prior success parameter", alpha, "Prior failure parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, r, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_r>() + bytes_of_a_row_of<T_alpha>()
          + bytes_of_a_row_of<T_beta>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: r, alpha, beta; n is integer data, read in place)
      operand_run_by_chunks o[3] = {operand_of(r, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& r_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool r_has_vars = !is_constant<T_r>::value;
      constexpr bool alpha_has_vars = !is_constant<T_alpha>::value;
      constexpr bool beta_has_vars = !is_constant<T_beta>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      //// (pass 1, chunk by chunk: Stan's checks, r, alpha and beta positive finite; and Stan's any(n < 0))
      bool every_row_checks = true;
      bool an_n_below_0 = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(r_o, r, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const double r_dbl = r_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  every_row_checks = every_row_checks && std::isfinite(r_dbl) && r_dbl > 0 && std::isfinite(alpha_dbl)
                      && alpha_dbl > 0 && std::isfinite(beta_dbl) && beta_dbl > 0;
                  if (n_at(i) < 0) an_n_below_0 = true;
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Number of successes parameter", stan::math::value_of(r));
            stan::math::check_positive_finite(function, "Prior success parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Prior failure parameter", stan::math::value_of(beta));
      }
      //// (Stan's explicit return for extreme values: 0, its gradients treated as zero)
      if (an_n_below_0) return 0.0;
      //// (pass 2, chunk by chunk: Stan's log_ccdf += C + log(F), and each row's partials)
      double log_ccdf = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  if (n_at(i) == std::numeric_limits<int>::max()) {
                        //// (Stan's explicit return for extreme values: negative infinity, with the partials of the rows
                        ////  before it)
                        return stan::math::var(
                            new node_of_a_function_run_by_chunks<3>(stan::math::negative_infinity(), o, i, rows_of_a_chunk));
                  }
                  const int n_dbl = n_at(i);
                  const double r_dbl = r_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  const double b_plus_n = beta_dbl + n_dbl;
                  const double r_plus_n = r_dbl + n_dbl;
                  const double a_plus_r = alpha_dbl + r_dbl;
                  const double F = hypergeometric_3F2(
                      std::initializer_list<double>{1.0, b_plus_n + 1.0, r_plus_n + 1.0},
                      std::initializer_list<double>{n_dbl + 2.0, a_plus_r + b_plus_n + 1.0}, 1.0);
                  const double C = lgamma(r_plus_n + 1.0) + lbeta(a_plus_r, b_plus_n + 1.0) - lgamma(r_dbl)
                      - lbeta(alpha_dbl, beta_dbl) - lgamma(n_dbl + 2.0);
                  log_ccdf += C + stan::math::log(F);
                  if constexpr (r_has_vars || alpha_has_vars || beta_has_vars) {
                        const double digamma_n_r_alpha_beta = digamma(a_plus_r + b_plus_n + 1.0);
                        double dF[6];
                        grad_F32<false, beta_has_vars, r_has_vars, false, true, false>(
                            dF, 1.0, b_plus_n + 1.0, r_plus_n + 1.0, n_dbl + 2.0, a_plus_r + b_plus_n + 1.0, 1.0,
                            precision, max_steps);
                        //// (alpha's two terms, added in Stan's order)
                        double alpha_first = 0.0;
                        double alpha_second = 0.0;
                        if constexpr (r_has_vars || alpha_has_vars) {
                              const double digamma_r_alpha = digamma(a_plus_r);
                              if constexpr (!is_constant_all<T_r>::value) {
                                    r_o.take_the_partial(i, digamma(r_plus_n + 1)
                                                                + (digamma_r_alpha - digamma_n_r_alpha_beta)
                                                                + (dF[2] + dF[4]) / F - digamma(r_dbl));
                              }
                              if constexpr (!is_constant_all<T_alpha>::value) {
                                    alpha_first
                                        = digamma_r_alpha - digamma_n_r_alpha_beta + dF[4] / F - digamma(alpha_dbl);
                              }
                        }
                        if constexpr (alpha_has_vars || beta_has_vars) {
                              const double digamma_alpha_beta = digamma(alpha_dbl + beta_dbl);
                              if constexpr (alpha_has_vars) alpha_second = digamma_alpha_beta;
                              if constexpr (beta_has_vars) {
                                    beta_o.take_the_partial(i, digamma(b_plus_n + 1) - digamma_n_r_alpha_beta
                                                                   + (dF[1] + dF[4]) / F
                                                                   - (digamma(beta_dbl) - digamma_alpha_beta));
                              }
                        }
                        if constexpr (alpha_has_vars) {
                              if (alpha_o.is_a_column) {
                                    alpha_o.take_the_partial(i, alpha_first + alpha_second);
                              } else {
                                    alpha_o.take_the_partial(i, alpha_first);
                                    alpha_o.take_the_partial(i, alpha_second);
                              }
                        }
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(log_ccdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
