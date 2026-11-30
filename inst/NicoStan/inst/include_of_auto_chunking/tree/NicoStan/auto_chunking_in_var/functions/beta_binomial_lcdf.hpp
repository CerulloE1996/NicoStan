#pragma once
//// beta_binomial_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_binomial_lcdf.hpp (its stock body), in its order, written
//// into the store of the evaluation made once. A sum over the rows: two passes of the chunks, as Stan's own loops,
//// (1) Stan's checks of the whole operands and its any(n < 0), before any maths (Stan's hypergeometric maths can throw
//// its own error), (2) the value and each row's partials; the one node's reverse adds the adjoint times the partials
//// chunk by chunk. The integer data n and N are read in place, never stored. Nothing bigger than min(50, chunk_size)
//// is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_binomial_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_N, typename T_size1, typename T_size2>
stan::return_type_t<T_size1, T_size2> beta_binomial_lcdf_by_chunks(const T_n& n,
                                                                   const T_N& N,
                                                                   const T_size1& alpha,
                                                                   const T_size2& beta) {

      using stan::math::digamma;
      using stan::math::grad_F32;
      using stan::math::hypergeometric_3F2;
      using stan::math::lbeta;
      using std::exp;
      using std::log;
      static constexpr const char* function = "beta_binomial_lcdf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "First prior sample size parameter", alpha,
                                         "Second prior sample size parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, N, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>() + bytes_of_a_row_of<T_size1>()
          + bytes_of_a_row_of<T_size2>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1: alpha, beta; n and N are integer data, read in place)
      operand_run_by_chunks o[2] = {operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_size1>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_size2>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      auto N_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_N>>::value) {
                  return N;
            } else {
                  return N.data()[i];
            }
      };
      //// (pass 1, chunk by chunk: Stan's checks, N non-negative, alpha and beta positive finite; and Stan's any(n < 0))
      bool every_row_checks = true;
      bool an_n_below_0 = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  every_row_checks = every_row_checks && N_at(i) >= 0 && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(beta_dbl) && beta_dbl > 0;
                  if (n_at(i) < 0) an_n_below_0 = true;
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_positive_finite(function, "First prior sample size parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Second prior sample size parameter", stan::math::value_of(beta));
      }
      if (an_n_below_0) {
            //// (Stan's explicit return for extreme values: negative infinity, its gradients treated as zero)
            return stan::math::var(stan::math::negative_infinity());
      }
      //// (pass 2, chunk by chunk: Stan's P += log(Pi), and each row's g / Pi; a row with n >= N is Stan's explicit
      ////  result for extreme values, its partials 0)
      double P = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double n_dbl = n_at(i);
                  const double N_dbl = N_at(i);
                  if (n_dbl >= N_dbl) {
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, 0.0);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  const double N_minus_n = N_dbl - n_dbl;
                  const double mu = alpha_dbl + n_dbl + 1;
                  const double nu = beta_dbl + N_minus_n - 1;
                  const double one = 1;
                  const double F = hypergeometric_3F2({one, mu, 1 - N_minus_n}, {n_dbl + 2, 1 - nu}, one);
                  double C = lbeta(nu, mu) - lbeta(alpha_dbl, beta_dbl) - lbeta(N_minus_n, n_dbl + 2);
                  C = F * exp(C) / (N_dbl + 1);
                  const double Pi = 1 - C;
                  P += log(Pi);
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        const double digammaDiff = digamma(alpha_dbl + beta_dbl) - digamma(mu + nu);
                        double dF[6];
                        grad_F32(dF, one, mu, 1 - N_minus_n, n_dbl + 2, 1 - nu, one);
                        if constexpr (alpha_has_vars) {
                              const double g = -C * (digamma(mu) - digamma(alpha_dbl) + digammaDiff + dF[1] / F);
                              alpha_o.take_the_partial(i, g / Pi);
                        }
                        if constexpr (beta_has_vars) {
                              const double g = -C * (digamma(nu) - digamma(beta_dbl) + digammaDiff - dF[4] / F);
                              beta_o.take_the_partial(i, g / Pi);
                        }
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
