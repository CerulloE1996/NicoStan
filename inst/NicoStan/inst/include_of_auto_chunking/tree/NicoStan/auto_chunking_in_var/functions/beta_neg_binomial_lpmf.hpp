#pragma once
//// beta_neg_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_neg_binomial_lpmf.hpp, term for term and in its order (Stan's
//// one loop over the rows, each term worked out in that row as Stan does). The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data
//// n is read in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_r, typename T_alpha, typename T_beta>
stan::return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_lpmf_by_chunks(const T_n& n,
                                                                           const T_r& r,
                                                                           const T_alpha& alpha,
                                                                           const T_beta& beta) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lbeta;
      using stan::math::lgamma;
      static constexpr const char* function = "beta_neg_binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Number of successes parameter", r,
                                         "Prior success parameter", alpha, "Prior failure parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, r, alpha, beta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_r>()
          + bytes_of_a_row_of<T_alpha>() + bytes_of_a_row_of<T_beta>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: r, alpha, beta; n is integer data, read in place)
      operand_run_by_chunks o[3] = {operand_of(r, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& r_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool r_has_vars = !stan::is_constant_all<T_r>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      if constexpr (!include_summand<propto, T_r, T_alpha, T_beta>::value) {
            return 0.0;
      }
      double logp = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(r_o, r, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const double r_i = r_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: n nonnegative; r, alpha, beta positive finite; a row out of bounds takes no maths)
                  if (!(n_i >= 0 && std::isfinite(r_i) && r_i > 0 && std::isfinite(alpha_i) && alpha_i > 0
                        && std::isfinite(beta_i) && beta_i > 0)) {
                        every_row_checks = false;
                        continue;
                  }
                  if constexpr (include_summand<propto>::value) {
                        logp -= lgamma(n_i + 1);
                  }
                  const double lbeta_denominator = lbeta(r_i, alpha_i);
                  const double lgamma_numerator = lgamma(n_i + beta_i);
                  const double lgamma_denominator = lgamma(beta_i);
                  const double lbeta_numerator = lbeta(n_i + r_i, alpha_i + beta_i);
                  logp += lbeta_numerator + lgamma_numerator - lbeta_denominator - lgamma_denominator;
                  const double digamma_n_r_alpha_beta = digamma(n_i + r_i + alpha_i + beta_i);
                  //// (alpha's two partials of the row, added in Stan's order: into a column's place as their sum, into a
                  ////  scalar's sum one after the other)
                  double partial_of_alpha = 0.0;
                  if constexpr (r_has_vars || alpha_has_vars) {
                        const double digamma_r_alpha = digamma(r_i + alpha_i);
                        if constexpr (r_has_vars) {
                              r_o.take_the_partial(i,
                                                   digamma(n_i + r_i) - digamma_n_r_alpha_beta
                                                       - (digamma(r_i) - digamma_r_alpha));
                        }
                        if constexpr (alpha_has_vars) {
                              partial_of_alpha = -digamma_n_r_alpha_beta - (digamma(alpha_i) - digamma_r_alpha);
                        }
                  }
                  if constexpr (beta_has_vars || alpha_has_vars) {
                        const double digamma_alpha_beta = digamma(alpha_i + beta_i);
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i,
                                                      digamma_alpha_beta - digamma_n_r_alpha_beta
                                                          + digamma(n_i + beta_i) - digamma(beta_i));
                        }
                        if constexpr (alpha_has_vars) {
                              if (alpha_o.is_a_column) {
                                    alpha_o.take_the_partial(i, partial_of_alpha + digamma_alpha_beta);
                              } else {
                                    alpha_o.take_the_partial(i, partial_of_alpha);
                                    alpha_o.take_the_partial(i, digamma_alpha_beta);
                              }
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_positive_finite(function, "Number of successes parameter", stan::math::value_of(r));
            stan::math::check_positive_finite(function, "Prior success parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Prior failure parameter", stan::math::value_of(beta));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
