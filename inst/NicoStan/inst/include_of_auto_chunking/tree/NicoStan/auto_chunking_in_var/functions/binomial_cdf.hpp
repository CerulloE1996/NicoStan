#pragma once
//// binomial_cdf, chunk by chunk (the cdf design: two passes over the chunks, as dirichlet_lpdf; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/binomial_cdf.hpp (its stock body), in
//// its order. Pass 1, chunk by chunk: Stan's checks, its return for a negative n, the product P and each row's
//// partial before P (Stan's partials[i] -= ...) into the store of the evaluation made once; pass 2, chunk by chunk:
//// each row's partial times P, Stan's last loop. The integer data n and N are read in place, never stored and never
//// in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/binomial_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_N, typename T_prob>
stan::return_type_t<T_prob> binomial_cdf_by_chunks(const T_n& n,
                                                   const T_N& N,
                                                   const T_prob& theta) {

      using stan::math::beta;
      using stan::math::inc_beta;
      using std::pow;
      static constexpr const char* function = "binomial_cdf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, N, theta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: theta; n and N are integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(theta, R)};
      operand_run_by_chunks& theta_o = o[0];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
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
      //// (pass 1, chunk by chunk)
      double P = 1.0;
      bool every_row_checks = true;
      bool an_n_is_negative = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double theta_dbl = theta_o.value(i);
                  //// (Stan's checks: N nonnegative; theta in [0, 1]. Stan's first loop: a negative n returns 0)
                  every_row_checks = every_row_checks && N_i >= 0 && theta_dbl >= 0.0 && theta_dbl <= 1.0;
                  an_n_is_negative = an_n_is_negative || n_i < 0;
                  double partial_i = 0.0;
                  //// (a row with n >= N: Stan's continue, its partial 0)
                  if (every_row_checks && !an_n_is_negative && !(n_i >= N_i)) {
                        const double n_dbl = n_i;
                        const double N_dbl = N_i;
                        const double Pi = inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - theta_dbl);
                        P *= Pi;
                        if constexpr (theta_has_vars) {
                              const double denom = beta(N_dbl - n_dbl, n_dbl + 1) * Pi;
                              partial_i = -(pow(theta_dbl, n_dbl) * pow(1 - theta_dbl, N_dbl - n_dbl - 1) / denom);
                        }
                  }
                  if constexpr (theta_has_vars) theta_o.take_the_partial(i, partial_i);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if (an_n_is_negative) {
            //// (Stan's explicit return for a negative n: 0, its gradient 0)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials[i] *= P)
      if constexpr (theta_has_vars) {
            if (theta_o.is_a_column) {
                  //// (now the factor of its partials, applied in the reverse; no second pass over the store)
                  theta_o.factor_of_the_partials *= P;
                  // for (long s = 0; s < R; s += rows_of_a_chunk) {
                  //       const long e = std::min(R, s + rows_of_a_chunk);
                  //       for (long i = s; i < e; i++) theta_o.partials[i] *= P;
                  // }
            } else {
                  theta_o.partial_of_the_scalar *= P;
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
