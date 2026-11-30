#pragma once
//// binomial_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/binomial_lccdf.hpp (its stock body), in its order, written into the store
//// of the evaluation made once. The forward runs the value and each row's partials chunk by chunk; the one node's
//// reverse adds the adjoint times the partials chunk by chunk. Stan's return at the first row with n >= N (-infinity,
//// with the partials of the rows before it) is kept: the rows from it on take partial 0 and no maths. The integer
//// data n and N are read in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/binomial_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_N, typename T_prob>
stan::return_type_t<T_prob> binomial_lccdf_by_chunks(const T_n& n,
                                                     const T_N& N,
                                                     const T_prob& theta) {

      using stan::math::beta;
      using stan::math::inc_beta;
      using std::log;
      using std::pow;
      static constexpr const char* function = "binomial_lccdf";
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
      double P = 0.0;
      bool every_row_checks = true;
      bool an_n_is_negative = false;
      bool stopped_at_n_at_least_N = false;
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
                  if (every_row_checks && !an_n_is_negative && !stopped_at_n_at_least_N) {
                        const double n_dbl = n_i;
                        const double N_dbl = N_i;
                        if (n_dbl >= N_dbl) {
                              //// (Stan's return of -infinity here, with the partials of the rows before)
                              stopped_at_n_at_least_N = true;
                        } else {
                              const double Pi = 1.0 - inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - theta_dbl);
                              P += log(Pi);
                              if constexpr (theta_has_vars) {
                                    const double denom = beta(N_dbl - n_dbl, n_dbl + 1) * Pi;
                                    partial_i = pow(theta_dbl, n_dbl) * pow(1 - theta_dbl, N_dbl - n_dbl - 1) / denom;
                              }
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
      const double value = stopped_at_n_at_least_N ? stan::math::NEGATIVE_INFTY : P;
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
