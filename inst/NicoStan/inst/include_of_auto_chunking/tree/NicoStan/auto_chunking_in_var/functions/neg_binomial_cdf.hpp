#pragma once
//// neg_binomial_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_cdf.hpp, term for term and in its order (0 when a
//// count is negative; 1 at a count equal to the largest int, the partials of the rows before it kept as they stand; per
//// row p = beta / (beta + 1), P_i = inc_beta(alpha, n + 1, p), the product P; the partial of alpha
//// inc_beta_dda(alpha, n + 1, p, digamma(alpha), digamma(n + alpha + 1)) / P_i, of beta inc_beta_ddz(alpha, n + 1, p)
//// d / P_i; then every partial times P), written into the store of the evaluation made once instead of the
//// VectorBuilders Stan makes. The counts n are read in place as data. The first pass, chunk by chunk, fills the rows and
//// makes Stan's checks and its test for a negative count; the second runs the value and each row's partials chunk by
//// chunk (the calculator's chunk length); the third multiplies the partials by P chunk by chunk; the one node's reverse
//// adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta_dda.hpp>
#include <stan/math/prim/fun/inc_beta_ddz.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <limits>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_cdf_by_chunks(const T_n& n,
                                                                     const T_shape& alpha,
                                                                     const T_inv_scale& beta) {

      static constexpr const char* function = "neg_binomial_cdf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, alpha, beta));
      //// (was: const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R); now the recipe's calculator call)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the counts, read in place; operands 0, 1: alpha, beta)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (the first pass: the rows filled, Stan's checks (alpha and beta positive finite) and its test for a negative
      ////  count over the rows of n)
      bool every_row_checks = true;
      bool a_count_is_negative = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            fill_the_rows_of(beta_o, beta, s, c);
            for (long i = s; i < s + c; i++) {
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  every_row_checks = every_row_checks && std::isfinite(alpha_i) && alpha_i > 0 && std::isfinite(beta_i)
                      && beta_i > 0;
                  if (stan::is_vector<T_n>::value || i == 0) {
                        a_count_is_negative = a_count_is_negative || (n_vec[i] < 0);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stans_check_on_the_rows(function, "Shape parameter", alpha_o, R, stans_check_of_a_row::positive_finite);
            stans_check_on_the_rows(function, "Inverse scale parameter", beta_o, R,
                                    stans_check_of_a_row::positive_finite);
      }
      if (a_count_is_negative) {
            //// (Stan's return of 0, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(0.0, o, 0, rows_of_a_chunk));
      }
      //// (the second pass: Stan's rows, their product and their partials)
      double P = 1.0;
      //// (cut EX4b: a scalar alpha's digamma once, as stock's digamma_alpha_vec, sized to alpha,
      ////  prim/prob/neg_binomial_cdf.hpp :63-72)
      double digamma_alpha_of_a_scalar = 0.0;
      if constexpr (alpha_has_vars) {
            if (!alpha_o.is_a_column) digamma_alpha_of_a_scalar = stan::math::digamma(alpha_o.value(0));
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  if (n_vec[i] == std::numeric_limits<int>::max()) {
                        //// (Stan's return of 1, with the partials of the rows before this one as they stand)
                        for (int k = 0; k < 2; k++) {
                              if (!o[k].has_vars || !o[k].is_a_column) continue;
                              for (long j = i; j < R; j++) o[k].partials[j] = 0.0;
                        }
                        return stan::math::var(new node_of_a_function_run_by_chunks<2>(1.0, o, R, rows_of_a_chunk));
                  }
                  const double n_dbl = n_vec[i];
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
                  const double p_dbl = beta_dbl * inv_beta_p1;
                  const double d_dbl = stan::math::square(inv_beta_p1);
                  const double P_i = stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
                  P *= P_i;
                  if constexpr (alpha_has_vars) {
                        // const double digamma_alpha = stan::math::digamma(alpha_dbl);
                        const double digamma_alpha
                            = alpha_o.is_a_column ? stan::math::digamma(alpha_dbl) : digamma_alpha_of_a_scalar;
                        const double digamma_sum = stan::math::digamma(n_dbl + alpha_dbl + 1);
                        alpha_o.take_the_partial(i, stan::math::inc_beta_dda(alpha_dbl, n_dbl + 1, p_dbl, digamma_alpha,
                                                                             digamma_sum)
                                                        / P_i);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, stan::math::inc_beta_ddz(alpha_dbl, n_dbl + 1.0, p_dbl) * d_dbl / P_i);
                  }
            }
      }
      //// (Stan's last step: every partial of every operand times the product P, chunk by chunk)
      for (int k = 0; k < 2; k++) {
            operand_run_by_chunks& o_k = o[k];
            if (!o_k.has_vars) continue;
            if (!o_k.is_a_column) {
                  o_k.partial_of_the_scalar *= P;
                  continue;
            }
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) o_k.partials[i] *= P;
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
