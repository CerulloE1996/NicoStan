#pragma once
//// beta_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_binomial_lpmf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the VectorBuilders Stan makes (a VectorBuilder of scalars
//// only is Stan's one number, made once here as there). The forward runs the value and each row's partials chunk by
//// chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data n and N are read
//// in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_N, typename T_size1, typename T_size2>
stan::return_type_t<T_size1, T_size2> beta_binomial_lpmf_by_chunks(const T_n& n,
                                                                   const T_N& N,
                                                                   const T_size1& alpha,
                                                                   const T_size2& beta) {

      using stan::math::binomial_coefficient_log;
      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lbeta;
      static constexpr const char* function = "beta_binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "First prior sample size parameter", alpha,
                                         "Second prior sample size parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, N, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_size1>() + bytes_of_a_row_of<T_size2>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1: alpha, beta; n and N are integer data, read in place)
      operand_run_by_chunks o[2] = {operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_size1>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_size2>::value;
      constexpr bool n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
      constexpr bool N_is_a_number = std::is_integral<std::decay_t<T_N>>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (n_is_a_number) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      auto N_at = [&](const long i) -> int {
            if constexpr (N_is_a_number) {
                  return N;
            } else {
                  return N.data()[i];
            }
      };
      if constexpr (!include_summand<propto, T_size1, T_size2>::value) {
            return 0.0;
      }
      //// (Stan's VectorBuilders whose operands are all scalars: one number each, made once, here only when those
      ////  scalars pass Stan's checks; a scalar that fails them fails every row, and Stan's checks throw)
      const bool alpha_is_a_number = !alpha_o.is_a_column;
      const bool beta_is_a_number = !beta_o.is_a_column;
      const double a0 = alpha_o.number;
      const double b0 = beta_o.number;
      const bool a0_checks = std::isfinite(a0) && a0 > 0;
      const bool b0_checks = std::isfinite(b0) && b0 > 0;
      double normalizing_constant_once = 0.0;
      if constexpr (include_summand<propto>::value && n_is_a_number && N_is_a_number) {
            if (N_at(0) >= 0 && n_at(0) >= 0 && n_at(0) <= N_at(0)) {
                  normalizing_constant_once = binomial_coefficient_log(N_at(0), n_at(0));
            }
      }
      const bool alpha_beta_are_numbers = alpha_is_a_number && beta_is_a_number;
      const bool once_ab = alpha_beta_are_numbers && a0_checks && b0_checks;
      const double lbeta_denominator_once = once_ab ? lbeta(a0, b0) : 0.0;
      const double digamma_alpha_plus_beta_once = once_ab ? digamma(a0 + b0) : 0.0;
      const bool N_alpha_beta_are_numbers = N_is_a_number && alpha_beta_are_numbers;
      const double digamma_diff_once = (N_alpha_beta_are_numbers && once_ab && N_at(0) >= 0)
                                           ? digamma_alpha_plus_beta_once - digamma(N_at(0) + a0 + b0)
                                           : 0.0;
      const bool n_alpha_are_numbers = n_is_a_number && alpha_is_a_number;
      double digamma_n_plus_alpha_once = 0.0;
      double digamma_alpha_once = 0.0;
      double digamma_beta_once = 0.0;
      if constexpr (alpha_has_vars) {
            if (n_alpha_are_numbers && a0_checks && n_at(0) >= 0) digamma_n_plus_alpha_once = digamma(n_at(0) + a0);
            if (alpha_is_a_number && a0_checks) digamma_alpha_once = digamma(a0);
      }
      if constexpr (beta_has_vars) {
            if (beta_is_a_number && b0_checks) digamma_beta_once = digamma(b0);
      }
      double logp = 0.0;
      bool every_row_checks = true;
      bool an_n_is_out_of_range = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: N nonnegative; alpha, beta positive finite; a row out of bounds takes no maths)
                  if (!(N_i >= 0 && std::isfinite(alpha_i) && alpha_i > 0 && std::isfinite(beta_i) && beta_i > 0)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's n < 0 or n > N: the log density is LOG_ZERO)
                  if (n_i < 0 || n_i > N_i) {
                        an_n_is_out_of_range = true;
                        continue;
                  }
                  //// (Stan's last loop: logp += normalizing_constant[i]; logp += lbeta_diff[i])
                  if constexpr (include_summand<propto>::value) {
                        logp += (n_is_a_number && N_is_a_number) ? normalizing_constant_once
                                                                 : binomial_coefficient_log(N_i, n_i);
                  }
                  const double lbeta_denominator = alpha_beta_are_numbers ? lbeta_denominator_once
                                                                          : lbeta(alpha_i, beta_i);
                  logp += lbeta(n_i + alpha_i, N_i - n_i + beta_i) - lbeta_denominator;
                  const double digamma_alpha_plus_beta = alpha_beta_are_numbers ? digamma_alpha_plus_beta_once
                                                                                : digamma(alpha_i + beta_i);
                  const double digamma_diff = N_alpha_beta_are_numbers
                                                  ? digamma_diff_once
                                                  : digamma_alpha_plus_beta - digamma(N_i + alpha_i + beta_i);
                  if constexpr (alpha_has_vars) {
                        const double digamma_n_plus_alpha = n_alpha_are_numbers ? digamma_n_plus_alpha_once
                                                                                : digamma(n_i + alpha_i);
                        const double digamma_alpha = alpha_is_a_number ? digamma_alpha_once : digamma(alpha_i);
                        alpha_o.take_the_partial(i, digamma_n_plus_alpha + digamma_diff - digamma_alpha);
                  }
                  if constexpr (beta_has_vars) {
                        const double digamma_beta = beta_is_a_number ? digamma_beta_once : digamma(beta_i);
                        beta_o.take_the_partial(i, digamma(N_i - n_i + beta_i) + digamma_diff - digamma_beta);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_positive_finite(function, "First prior sample size parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Second prior sample size parameter", stan::math::value_of(beta));
      }
      if (an_n_is_out_of_range) {
            //// (Stan's ops_partials.build(LOG_ZERO): the value LOG_ZERO, every partial zero)
            return stan::math::var(stan::math::LOG_ZERO);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
