#pragma once
//// hypergeometric_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own body of stan/math/prim/prob/hypergeometric_lpmf.hpp, term for term and in its order, on each
//// chunk of the rows. Every operand is integer data (an int or a std::vector<int>), read in place through Stan's own
//// scalar_seq_view, never stored; there are no vars, so no node and no partials: the value is a number. Each row's
//// checks are Stan's (n in [0, a], N >= n, N - n in [0, b], N in [0, a + b]); a row that fails takes no maths and,
//// after the chunks, Stan's own checks on the whole operands, in Stan's order, throw Stan's message. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/hypergeometric_lpmf_declared.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_N, typename T_a, typename T_b>
double hypergeometric_lpmf_by_chunks(const T_n& n,
                                     const T_N& N,
                                     const T_a& a,
                                     const T_b& b) {

      using stan::math::include_summand;
      static constexpr const char* function = "hypergeometric_lpmf";
      //// (Stan checks the sizes second, after n in [0, a]; when they do not match, Stan's first two checks run here in
      ////  Stan's order and throw Stan's message)
      const long R = static_cast<long>(stan::math::max_size(n, N, a, b));
      const bool sizes_match = (stan::math::size(n) == 1 || static_cast<long>(stan::math::size(n)) == R)
                               && (stan::math::size(N) == 1 || static_cast<long>(stan::math::size(N)) == R)
                               && (stan::math::size(a) == 1 || static_cast<long>(stan::math::size(a)) == R)
                               && (stan::math::size(b) == 1 || static_cast<long>(stan::math::size(b)) == R);
      if (!sizes_match) {
            stan::math::check_bounded(function, "Successes variable", stan::math::value_of(n), 0, a);
            stan::math::check_consistent_sizes(function, "Successes variable", n, "Draws parameter", N,
                                               "Successes in population parameter", a,
                                               "Failures in population parameter", b);
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>() + bytes_of_a_row_of<T_a>()
          + bytes_of_a_row_of<T_b>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (Stan's scalar_seq_view of each operand: a view, the rows read where they are)
      stan::scalar_seq_view<T_n> n_vec(n);
      stan::scalar_seq_view<T_N> N_vec(N);
      stan::scalar_seq_view<T_a> a_vec(a);
      stan::scalar_seq_view<T_b> b_vec(b);
      double logp = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_vec[i];
                  const int N_i = N_vec[i];
                  const int a_i = a_vec[i];
                  const int b_i = b_vec[i];
                  //// (Stan's checks of the row: n in [0, a]; N >= n; N - n in [0, b]; N in [0, a + b])
                  if (!(n_i >= 0 && n_i <= a_i && N_i >= n_i && N_i - n_i >= 0 && N_i - n_i <= b_i && N_i >= 0
                        && N_i <= a_i + b_i)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's own sum, one row at a time in Stan's order; only when the summand is kept)
                  if constexpr (include_summand<propto>::value) {
                        logp += stan::math::binomial_coefficient_log(a_i, n_i)
                                + stan::math::binomial_coefficient_log(b_i, N_i - n_i)
                                - stan::math::binomial_coefficient_log(a_i + b_i, N_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "Successes variable", stan::math::value_of(n), 0, a);
            stan::math::check_greater_or_equal(function, "Draws parameter", N, n);
            for (long i = 0; i < R; i++) {
                  stan::math::check_bounded(function, "Draws parameter minus successes variable", N_vec[i] - n_vec[i],
                                            0, b_vec[i]);
                  stan::math::check_bounded(function, "Draws parameter", N_vec[i], 0, a_vec[i] + b_vec[i]);
            }
      }
      if constexpr (!include_summand<propto>::value) {
            return 0.0;
      }
      return logp;

}

}  // namespace chunked_functions
}  // namespace nico
