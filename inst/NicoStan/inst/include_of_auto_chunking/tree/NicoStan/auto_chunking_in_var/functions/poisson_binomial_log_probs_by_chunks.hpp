#pragma once
//// poisson_binomial_log_probs, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own table of stan/math/prim/fun/poisson_binomial_log_probs.hpp,
//// alpha(i, j) = the log probability of j successes in the first i trials, made in Stan's order (alpha(i + 1, 0) =
//// alpha(i, 0) + log1m(theta_i); alpha(i + 1, j + 1) = log_sum_exp(alpha(i, j) + log(theta_i), alpha(i, j + 1) +
//// log1m(theta_i)) for j < min(y, i); alpha(i + 1, i + 1) = alpha(i, i) + log(theta_i) for i < y), its (K + 1)(y + 1)
//// numbers taken once from the store of the evaluation made once, the trials read chunk by chunk. Its gradient is the
//// same table run backwards, Stan's own derivatives of each step (log_sum_exp's inv_logit(u - v) and inv_logit(v - u);
//// log's 1 / theta; log1m's -1 / (1 - theta)), with two rows of y + 1 numbers taken once from the same store; each
//// trial's partial is written into the operand's store chunk by chunk. The three functions that read the table
//// (poisson_binomial_cdf, lccdf, lcdf) give the seeds of its last row. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (row i of the table, its j-th number: the table is (K + 1) rows of y_max + 1 numbers)
inline double& number_of_the_table(double* table,
                                   const long i,
                                   const long j,
                                   const long y_max) {

      return table[i * (y_max + 1) + j];

}
//// (Stan's own checks of the three functions, in Stan's order, run only when a count or a trial is out of bounds, so
////  that they throw Stan's message: each count in [0, K], then theta finite and in [0, 1])
template <typename T_y, typename T_theta>
inline void stans_checks_of_poisson_binomial(const char* function,
                                             const T_y& y,
                                             const T_theta& theta) {

      stan::scalar_seq_view<T_y> y_vec(y);
      const long m = std::max<long>(static_cast<long>(stan::math::size(y)), 1L);
      for (long t = 0; t < m; ++t) {
            stan::math::check_bounded(function, "Successes variable", y_vec[t], 0, theta.size());
            stan::math::check_finite(function, "Probability parameters", stan::math::value_of(theta));
            stan::math::check_bounded(function, "Probability parameters", stan::math::value_of(theta), 0.0, 1.0);
      }

}
//// (the table forward, Stan's order, the trials chunk by chunk; false, and nothing more computed, at the first trial
////  out of Stan's bounds (theta finite and in [0, 1]), whose check is Stan's own)
template <typename T_theta>
inline bool fill_the_table_of_poisson_binomial(operand_run_by_chunks& theta_o,
                                               const T_theta& theta,
                                               const long K,
                                               const long y_max,
                                               const long rows_of_a_chunk,
                                               double* table) {

      number_of_the_table(table, 0, 0, y_max) = 0.0;
      for (long s = 0; s < K; s += rows_of_a_chunk) {
            const long c = std::min(K - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, c);
            for (long i = s; i < s + c; i++) {
                  const double theta_i = theta_o.value(i);
                  if (!(std::isfinite(theta_i) && theta_i >= 0.0 && theta_i <= 1.0)) return false;
                  const double log_theta_i = std::log(theta_i);
                  const double log1m_theta_i = stan::math::log1m(theta_i);
                  //// (no success in i trials)
                  number_of_the_table(table, i + 1, 0, y_max) = number_of_the_table(table, i, 0, y_max) + log1m_theta_i;
                  //// (0 < j < i successes in i trials)
                  const long last = std::min(y_max, i);
                  for (long j = 0; j < last; j++) {
                        number_of_the_table(table, i + 1, j + 1, y_max)
                            = stan::math::log_sum_exp(number_of_the_table(table, i, j, y_max) + log_theta_i,
                                                      number_of_the_table(table, i, j + 1, y_max) + log1m_theta_i);
                  }
                  //// (i successes in i trials)
                  if (i < y_max) {
                        number_of_the_table(table, i + 1, i + 1, y_max)
                            = number_of_the_table(table, i, i, y_max) + log_theta_i;
                  }
            }
      }
      return true;

}
//// (Stan's log_sum_exp of the last row's numbers 0 to y, as Stan's prim log_sum_exp of a vector takes it: its largest
////  number plus the log of the sum of exp of each number less the largest)
inline double log_sum_exp_of_the_last_row(double* table,
                                          const long K,
                                          const long y,
                                          const long y_max) {

      double largest = stan::math::NEGATIVE_INFTY;
      for (long j = 0; j <= y; j++) largest = std::max(largest, number_of_the_table(table, K, j, y_max));
      if (!std::isfinite(largest)) return largest;
      double sum = 0.0;
      for (long j = 0; j <= y; j++) sum += std::exp(number_of_the_table(table, K, j, y_max) - largest);
      return largest + std::log(sum);

}
//// (the table backwards from the seeds of its last row (y_max + 1 numbers, the adjoints of alpha(K, j)): each trial's
////  partial into the operand's store, the trials chunk by chunk from the last; two rows of adjoints taken once)
inline void run_the_table_of_poisson_binomial_backwards(operand_run_by_chunks& theta_o,
                                                        const long K,
                                                        const long y_max,
                                                        const long rows_of_a_chunk,
                                                        double* table,
                                                        const double* seeds_of_the_last_row) {

      double* adjoints_of_the_next_row = ::nico::auto_chunking::numbers_of_the_evaluation(y_max + 1);
      double* adjoints_of_this_row = ::nico::auto_chunking::numbers_of_the_evaluation(y_max + 1);
      for (long j = 0; j <= y_max; j++) adjoints_of_the_next_row[j] = seeds_of_the_last_row[j];
      const long last_chunk_start = ((K - 1) / rows_of_a_chunk) * rows_of_a_chunk;
      for (long s = last_chunk_start; s >= 0; s -= rows_of_a_chunk) {
            const long e = std::min(K, s + rows_of_a_chunk);
            for (long i = e - 1; i >= s; i--) {
                  const double theta_i = theta_o.value(i);
                  const double log_theta_i = std::log(theta_i);
                  const double log1m_theta_i = stan::math::log1m(theta_i);
                  const long last = std::min(y_max, i);
                  for (long j = 0; j <= last; j++) adjoints_of_this_row[j] = 0.0;
                  double adjoint_of_log_theta = 0.0;
                  double adjoint_of_log1m_theta = 0.0;
                  //// (no success in i + 1 trials)
                  const double g_0 = adjoints_of_the_next_row[0];
                  adjoints_of_this_row[0] += g_0;
                  adjoint_of_log1m_theta += g_0;
                  //// (Stan's log_sum_exp steps: u = alpha(i, j) + log(theta_i), v = alpha(i, j + 1) + log1m(theta_i))
                  for (long j = 0; j < last; j++) {
                        const double g = adjoints_of_the_next_row[j + 1];
                        const double u = number_of_the_table(table, i, j, y_max) + log_theta_i;
                        const double v = number_of_the_table(table, i, j + 1, y_max) + log1m_theta_i;
                        const double g_u = g * stan::math::inv_logit(u - v);
                        const double g_v = g * stan::math::inv_logit(v - u);
                        adjoints_of_this_row[j] += g_u;
                        adjoint_of_log_theta += g_u;
                        adjoints_of_this_row[j + 1] += g_v;
                        adjoint_of_log1m_theta += g_v;
                  }
                  //// (i + 1 successes in i + 1 trials)
                  if (i < y_max) {
                        const double g = adjoints_of_the_next_row[i + 1];
                        adjoints_of_this_row[i] += g;
                        adjoint_of_log_theta += g;
                  }
                  //// (Stan's log and log1m derivatives into theta_i's partial)
                  theta_o.take_the_partial(i, adjoint_of_log_theta / theta_i - adjoint_of_log1m_theta / (1.0 - theta_i));
                  std::swap(adjoints_of_the_next_row, adjoints_of_this_row);
            }
      }

}

}  // namespace chunked_functions
}  // namespace nico
