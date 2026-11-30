#pragma once
//// beta_binomial_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_binomial_cdf.hpp (its stock body), in its order, written
//// into the store of the evaluation made once. A cdf is a product over the rows, P = prod Pi, and Stan's partials are
//// g / Pi times P: three passes of the chunks, as Stan's own loops, (1) Stan's checks of the whole operands and its
//// any(n < 0), before any maths (Stan's hypergeometric maths can throw its own error), (2) P and each row's g / Pi,
//// (3) each partial times P; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer
//// data n and N are read in place, never stored. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_binomial_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_N, typename T_size1, typename T_size2>
stan::return_type_t<T_size1, T_size2> beta_binomial_cdf_by_chunks(const T_n& n,
                                                                  const T_N& N,
                                                                  const T_size1& alpha,
                                                                  const T_size2& beta) {

      using stan::math::digamma;
      using stan::math::grad_F32;
      using stan::math::hypergeometric_3F2;
      using stan::math::lbeta;
      using std::exp;
      static constexpr const char* function = "beta_binomial_cdf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "First prior sample size parameter", alpha,
                                         "Second prior sample size parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, N, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>() + bytes_of_a_row_of<T_size1>()
          + bytes_of_a_row_of<T_size2>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes, the calculator's measure of a thread's cache share; past it, worked out again by the reverse
      ////  chunk by chunk from Stan's own partial lines below (kind 3), as inv_gamma_lpdf.hpp:29-44; kind 3 only when
      ////  its columns of vars outnumber its columns of numbers, which operand_of copies into the store for the reverse)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_size1>>::value && !stan::is_constant_all<T_size1>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_size2>>::value && !stan::is_constant_all<T_size2>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_size1>>::value && stan::is_constant_all<T_size1>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_size2>>::value && stan::is_constant_all<T_size2>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1: alpha, beta; n and N are integer data, read in place)
      operand_run_by_chunks o[2] = {operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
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
            //// (Stan's explicit return for extreme values: 0, its gradients treated as zero)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's P *= Pi, and each row's g / Pi; a row with n >= N is Stan's explicit result
      ////  for extreme values, Pi taken as 1 and its partials 0)
      double P = 1.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const int n_int = n_at(i);
                  const int N_int = N_at(i);
                  if (n_int >= N_int) {
                        if (alpha_has_vars && !(alpha_o.is_a_column && kind_of_the_partials == 3)) {
                              alpha_o.take_the_partial(i, 0.0);
                        }
                        if (beta_has_vars && !(beta_o.is_a_column && kind_of_the_partials == 3)) {
                              beta_o.take_the_partial(i, 0.0);
                        }
                        continue;
                  }
                  const double n_dbl = n_int;
                  const double N_dbl = N_int;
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
                  P *= Pi;
                  //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
                  const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && kind_of_the_partials == 3);
                  const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && kind_of_the_partials == 3);
                  if (alpha_takes_it_here || beta_takes_it_here) {
                        const double digammaDiff = digamma(alpha_dbl + beta_dbl) - digamma(mu + nu);
                        double dF[6];
                        grad_F32(dF, one, mu, 1 - N_minus_n, n_dbl + 2, 1 - nu, one);
                        if (alpha_takes_it_here) {
                              const double g = -C * (digamma(mu) - digamma(alpha_dbl) + digammaDiff + dF[1] / F);
                              alpha_o.take_the_partial(i, g / Pi);
                        }
                        if (beta_takes_it_here) {
                              const double g = -C * (digamma(nu) - digamma(beta_dbl) + digammaDiff - dF[4] / F);
                              beta_o.take_the_partial(i, g / Pi);
                        }
                  }
            }
      }
      //// (pass 3, chunk by chunk: Stan's partials *= P)
      if constexpr (alpha_has_vars) {
            if (!alpha_o.is_a_column) alpha_o.partial_of_the_scalar *= P;
      }
      if constexpr (beta_has_vars) {
            if (!beta_o.is_a_column) beta_o.partial_of_the_scalar *= P;
      }
      //// (a column's: now the factor of its partials, applied in the reverse; no second pass over the store)
      if (alpha_o.is_a_column) alpha_o.factor_of_the_partials *= P;
      if (beta_o.is_a_column) beta_o.factor_of_the_partials *= P;
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       if constexpr (alpha_has_vars) {
      //             if (alpha_o.is_a_column) {
      //                   for (long i = s; i < e; i++) alpha_o.partials[i] *= P;
      //             }
      //       }
      //       if constexpr (beta_has_vars) {
      //             if (beta_o.is_a_column) {
      //                   for (long i = s; i < e; i++) beta_o.partials[i] *= P;
      //             }
      //       }
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's own partial lines of beta_binomial_cdf, as pass 2 above takes them, worked out once an element
            ////  for both columns: g / Pi into the room of each column asked for, 0 for an element with n >= N; the
            ////  factor P is each column's factor_of_the_partials, applied by the reverse. The integer data read where
            ////  they are: two pointers and two numbers, nothing else captured; grad_F32's six numbers from the store of
            ////  the evaluation, taken once a chunk and given back at its end)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int* const N_data = [&]() -> const int* {
                  if constexpr (std::is_integral<std::decay_t<T_N>>::value) {
                        return nullptr;
                  } else {
                        return N.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return n;
                  } else {
                        return 0;
                  }
            }();
            const int N_one = [&]() -> int {
                  if constexpr (std::is_integral<std::decay_t<T_N>>::value) {
                        return N;
                  } else {
                        return 0;
                  }
            }();
            const auto lines = [n_data, N_data, n_one, N_one](const operand_run_by_chunks* operands,
                                                              const long s,
                                                              const long m,
                                                              double* const* rooms) {

                  const operand_run_by_chunks& alpha_r = operands[0];
                  const operand_run_by_chunks& beta_r = operands[1];
                  double* const alpha_room = rooms[0];
                  double* const beta_room = rooms[1];
                  double* const dF = ::nico::auto_chunking::numbers_of_the_evaluation(6);
                  for (long i = s; i < s + m; i++) {
                        const int n_int = n_data != nullptr ? n_data[i] : n_one;
                        const int N_int = N_data != nullptr ? N_data[i] : N_one;
                        if (n_int >= N_int) {
                              if (alpha_room != nullptr) alpha_room[i - s] = 0.0;
                              if (beta_room != nullptr) beta_room[i - s] = 0.0;
                              continue;
                        }
                        const double n_dbl = n_int;
                        const double N_dbl = N_int;
                        const double alpha_dbl = alpha_r.value(i);
                        const double beta_dbl = beta_r.value(i);
                        const double N_minus_n = N_dbl - n_dbl;
                        const double mu = alpha_dbl + n_dbl + 1;
                        const double nu = beta_dbl + N_minus_n - 1;
                        const double one = 1;
                        const double F = stan::math::hypergeometric_3F2({one, mu, 1 - N_minus_n}, {n_dbl + 2, 1 - nu}, one);
                        double C = stan::math::lbeta(nu, mu) - stan::math::lbeta(alpha_dbl, beta_dbl)
                                   - stan::math::lbeta(N_minus_n, n_dbl + 2);
                        C = F * std::exp(C) / (N_dbl + 1);
                        const double Pi = 1 - C;
                        const double digammaDiff = stan::math::digamma(alpha_dbl + beta_dbl) - stan::math::digamma(mu + nu);
                        stan::math::grad_F32(dF, one, mu, 1 - N_minus_n, n_dbl + 2, 1 - nu, one);
                        if (alpha_room != nullptr) {
                              const double g = -C * (stan::math::digamma(mu) - stan::math::digamma(alpha_dbl) + digammaDiff
                                                     + dF[1] / F);
                              alpha_room[i - s] = g / Pi;
                        }
                        if (beta_room != nullptr) {
                              const double g = -C * (stan::math::digamma(nu) - stan::math::digamma(beta_dbl) + digammaDiff
                                                     - dF[4] / F);
                              beta_room[i - s] = g / Pi;
                        }
                  }
                  ::nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(dF, 6);

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(P,
                                                                                                                                   o,
                                                                                                                                   R,
                                                                                                                                   rows_of_a_chunk,
                                                                                                                                   partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
