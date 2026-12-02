#pragma once
//// poisson_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562; copied from functions/poisson_binomial_cdf.hpp): Stan's own maths of
//// stan/math/prim/prob/poisson_binomial_lpmf.hpp, in its order: for each count y_t, x = Stan's table
//// poisson_binomial_log_probs(y_t, theta) and log_prob += x(y_t), the number alpha(K, y_t) of its last row. The table
//// is made once for the largest count (a count's numbers are the same in it: column j of the table reads only columns
//// j and below), from the store of the evaluation made once, the trials chunk by chunk
//// (functions/poisson_binomial_log_probs_by_chunks.hpp). The gradient: each count's seed, 1 on alpha(K, y_t), added
//// over the counts, the seeds of the last row; the table run backwards gives each trial's partial. The one node's
//// reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_log_probs_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lpmf_by_chunks(const T_y& y,
                                                             const T_theta& theta) {

      static constexpr const char* function = "poisson_binomial_lpmf";
      const long K = static_cast<long>(theta.size());
      stan::scalar_seq_view<T_y> y_vec(y);
      //// (Stan's max_sz = max(size(y), size_mvt(theta)); one theta vector, so size_mvt(theta) = 1)
      const long m = std::max<long>(static_cast<long>(stan::math::size(y)), 1L);
      //// (the counts in Stan's bounds, [0, K]; the largest count)
      long y_max = 0;
      for (long t = 0; t < m; t++) {
            const long y_t = y_vec[t];
            if (y_t < 0 || y_t > K) stans_checks_of_poisson_binomial(function, y, theta);
            y_max = std::max(y_max, y_t);
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_theta>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(std::max(K, 1L), bytes_of_a_row);
      //// (operand 0: theta, K rows)
      operand_run_by_chunks o[1] = {operand_of(theta, K)};
      operand_run_by_chunks& theta_o = o[0];
      //// (Enzo 22:0x, A1+A2 only: Stan's own calls under nested autodiff, no derived partials. Stock's table
      ////  alpha(i, j) of poisson_binomial_log_probs, row by row in Stan's own steps (alpha(i + 1, 0) = alpha(i, 0) +
      ////  log1m(theta_i); alpha(i + 1, j + 1) = log_sum_exp(alpha(i, j) + log(theta_i), alpha(i, j + 1) +
      ////  log1m(theta_i)) for j < min(y, i); alpha(i + 1, i + 1) = alpha(i, i) + log(theta_i) for i < y). The trials run
      ////  in chunks of the calculator's chunk length over the chunk's elements (trials times the W = y_max + 1 numbers of
      ////  a row); only the row at the start of each chunk is kept, in the store. Forward: the numbers, by Stan's own
      ////  prim calls. Reverse, chunks from the last: each chunk again under nested autodiff with the engine's
      ////  inside_the_engine guard, its first row and its trials as new vars of the chunk, Stan's own calls on vars,
      ////  then grad of the row's adjoints carried in dotted with its last row: the trials' partials and the adjoints
      ////  of its first row, carried to the chunk before.)
      //// using new_vars = ::nico::auto_chunking::new_vars_of_a_chunk;
      const long W = y_max + 1;
      const long trials_of_a_chunk = std::max(1L, rows_of_a_chunk / W);
      //// (cut PB3, cdb946f3's 02:1x: a row of W = y_max + 1 numbers wider than the calculator's rows of a chunk would
      ////  have to be cut across the row; the named stop until that cut exists)
      if (W > rows_of_a_chunk) {
            ::nico::auto_chunking::never_run_unchunked("poisson_binomial_lpmf: a row of the table wider than a chunk", W);
      }
      const long n_chunks = (K + trials_of_a_chunk - 1) / trials_of_a_chunk;
      double* const row = ::nico::auto_chunking::numbers_of_the_evaluation(W);
      double* const first_rows = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, n_chunks) * W);
      double* const adjoint_of_the_row = ::nico::auto_chunking::numbers_of_the_evaluation(W);
      //// (cut PB1, cdb946f3's 23:3x: stock's own order, prim/prob/poisson_binomial_lpmf.hpp :23-27, for each t its own
      ////  table poisson_binomial_log_probs(y_t, theta), a recurrence of width y_t + 1, and log_prob += x(y_t); with theta
      ////  of vars, that t's reverse seeded 1 on x(y_t), every column of the last row in it; no count of the y's and no
      ////  skip of a zero seed. Each trial's adjoint added over the t's into one sum, taken once after the last t)
      constexpr bool theta_has_vars = !stan::is_constant_all<T_theta>::value;
      double* const partial_of_a_trial = theta_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(std::max(K, 1L)) : nullptr;
      if constexpr (theta_has_vars) {
            for (long i = 0; i < K; i++) partial_of_a_trial[i] = 0.0;
      }
      //// (cut PB4a, as PB3: one chunk-sized table and one adjoint buffer made once before the counts loop, reused every chunk)
      constexpr bool pb4_number_callbacks = true;
      double* const chunk_table
          = (pb4_number_callbacks && theta_has_vars)
                ? ::nico::auto_chunking::numbers_of_the_evaluation((trials_of_a_chunk + 1) * W)
                : nullptr;
      double* const adj_buf
          = (pb4_number_callbacks && theta_has_vars) ? ::nico::auto_chunking::numbers_of_the_evaluation(W) : nullptr;
      stan::math::var* const first
          = (!pb4_number_callbacks && theta_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(W))
                : nullptr;
      stan::math::var* const theta_v
          = (!pb4_number_callbacks && theta_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(trials_of_a_chunk))
                : nullptr;
      stan::math::var* const cur
          = (!pb4_number_callbacks && theta_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(W))
                : nullptr;
      double log_prob = 0.0;
      bool theta_is_read = false;
      for (long t = 0; t < m; t++) {
            const long y_t = y_vec[t];
            const long W_t = y_t + 1;
            row[0] = 0.0;
            for (long j = 1; j < W_t; j++) row[j] = 0.0;
            bool every_trial_checks = true;
            for (long c = 0; c < n_chunks; c++) {
                  const long s = c * trials_of_a_chunk;
                  const long n = std::min(K - s, trials_of_a_chunk);
                  if (!theta_is_read) fill_the_rows_of(theta_o, theta, s, n);
                  for (long j = 0; j < W_t; j++) first_rows[c * W + j] = row[j];
                  for (long i = s; i < s + n; i++) {
                        const double theta_i = theta_o.value(i);
                        if (!(std::isfinite(theta_i) && theta_i >= 0.0 && theta_i <= 1.0)) {
                              every_trial_checks = false;
                              break;
                        }
                        const double log_theta_i = stan::math::log(theta_i);
                        const double log1m_theta_i = stan::math::log1m(theta_i);
                        //// (in place, from the highest column: column j + 1 reads columns j and j + 1 of the slice before)
                        if (i < y_t) row[i + 1] = row[i] + log_theta_i;
                        for (long j = std::min(y_t, i) - 1; j >= 0; j--) {
                              row[j + 1] = stan::math::log_sum_exp(row[j] + log_theta_i, row[j + 1] + log1m_theta_i);
                        }
                        row[0] = row[0] + log1m_theta_i;
                  }
                  if (!every_trial_checks) break;
            }
            if (!every_trial_checks) {
                  stans_checks_of_poisson_binomial(function, y, theta);
            }
            theta_is_read = true;
            log_prob += row[y_t];
            if constexpr (theta_has_vars) {
                  for (long j = 0; j < W_t; j++) adjoint_of_the_row[j] = 0.0;
                  adjoint_of_the_row[y_t] = 1.0;
                  if constexpr (pb4_number_callbacks) {
                        for (long c = n_chunks - 1; c >= 0; c--) {
                              const long s = c * trials_of_a_chunk;
                              const long n = std::min(K - s, trials_of_a_chunk);
                              for (long j = 0; j < W_t; j++) chunk_table[j] = first_rows[c * W + j];
                              for (long q = 0; q < n; q++) {
                                    const long i = s + q;
                                    const double theta_i = theta_o.value(i);
                                    const double log_theta_i = stan::math::log(theta_i);
                                    const double log1m_theta_i = stan::math::log1m(theta_i);
                                    const double* const prev = chunk_table + q * W;
                                    double* const next = chunk_table + (q + 1) * W;
                                    next[0] = prev[0] + log1m_theta_i;
                                    const long last = std::min(y_t, i);
                                    for (long j = 0; j < last; j++) {
                                          next[j + 1] = stan::math::log_sum_exp(prev[j] + log_theta_i, prev[j + 1] + log1m_theta_i);
                                    }
                                    if (i < y_t) next[i + 1] = prev[i] + log_theta_i;
                              }
                              double* adj_next = adjoint_of_the_row;
                              double* adj_prev = adj_buf;
                              for (long q = n - 1; q >= 0; q--) {
                                    const long i = s + q;
                                    const double theta_i = theta_o.value(i);
                                    const double log_theta_i = stan::math::log(theta_i);
                                    const double log1m_theta_i = stan::math::log1m(theta_i);
                                    const double* const prev = chunk_table + q * W;
                                    for (long j = 0; j < W_t; j++) adj_prev[j] = 0.0;
                                    double adj_log_theta = 0.0;
                                    double adj_log1m_theta = 0.0;
                                    if (i < y_t) {
                                          const double g = adj_next[i + 1];
                                          adj_prev[i] += g;
                                          adj_log_theta += g;
                                    }
                                    const long last = std::min(y_t, i);
                                    for (long j = last - 1; j >= 0; j--) {
                                          const double g = adj_next[j + 1];
                                          const double u = prev[j] + log_theta_i;
                                          const double v = prev[j + 1] + log1m_theta_i;
                                          const double g_u = g * stan::math::inv_logit(u - v);
                                          const double g_v = g * stan::math::inv_logit(v - u);
                                          adj_prev[j] += g_u;
                                          adj_log_theta += g_u;
                                          adj_prev[j + 1] += g_v;
                                          adj_log1m_theta += g_v;
                                    }
                                    const double g0 = adj_next[0];
                                    adj_prev[0] += g0;
                                    adj_log1m_theta += g0;
                                    partial_of_a_trial[i] += adj_log_theta / theta_i + adj_log1m_theta / (theta_i - 1.0);
                                    std::swap(adj_next, adj_prev);
                              }
                              if (adj_next != adjoint_of_the_row) {
                                    for (long j = 0; j < W_t; j++) adjoint_of_the_row[j] = adj_next[j];
                              }
                        }
                  } else {
                        for (long c = n_chunks - 1; c >= 0; c--) {
                              const long s = c * trials_of_a_chunk;
                              const long n = std::min(K - s, trials_of_a_chunk);
                              ::nico::auto_chunking::inside_the_engine in_a_chunk;
                              const stan::math::nested_rev_autodiff nested;
                              for (long j = 0; j < W_t; j++) new (first + j) stan::math::var(first_rows[c * W + j]);
                              for (long i = 0; i < n; i++) new (theta_v + i) stan::math::var(theta_o.value(s + i));
                              for (long j = 0; j < W_t; j++) new (cur + j) stan::math::var(first[j]);
                              stan::math::var seeded = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                                    for (long q = 0; q < n; q++) {
                                          const long i = s + q;
                                          const stan::math::var log_theta_i = stan::math::log(theta_v[q]);
                                          const stan::math::var log1m_theta_i = stan::math::log1m(theta_v[q]);
                                          if (i < y_t) cur[i + 1] = cur[i] + log_theta_i;
                                          for (long j = std::min(y_t, i) - 1; j >= 0; j--) {
                                                cur[j + 1] = stan::math::log_sum_exp(cur[j] + log_theta_i, cur[j + 1] + log1m_theta_i);
                                          }
                                          cur[0] = cur[0] + log1m_theta_i;
                                    }
                                    stan::math::var dotted = 0.0;
                                    for (long j = 0; j < W_t; j++) dotted += adjoint_of_the_row[j] * cur[j];
                                    return dotted;
                              });
                              seeded.grad();
                              for (long q = 0; q < n; q++) partial_of_a_trial[s + q] += theta_v[q].adj();
                              for (long j = 0; j < W_t; j++) adjoint_of_the_row[j] = first[j].adj();
                        }
                  }
            }
      }
      if constexpr (theta_has_vars) {
            for (long i = 0; i < K; i++) theta_o.take_the_partial(i, partial_of_a_trial[i]);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(log_prob, o, K, rows_of_a_chunk));
      //// (the table and its derived backward pass this replaces, kept)
      // double* table = ::nico::auto_chunking::numbers_of_the_evaluation((K + 1) * (y_max + 1));
      // if (!fill_the_table_of_poisson_binomial(theta_o, theta, K, y_max, rows_of_a_chunk, table)) {
      //       stans_checks_of_poisson_binomial(function, y, theta);
      // }
      // double log_prob = 0.0;
      // for (long t = 0; t < m; t++) {
      //       log_prob += number_of_the_table(table, K, y_vec[t], y_max);
      // }
      // double* seeds = ::nico::auto_chunking::numbers_of_the_evaluation(y_max + 1);
      // for (long j = 0; j <= y_max; j++) seeds[j] = 0.0;
      // for (long t = 0; t < m; t++) {
      //       seeds[y_vec[t]] += 1.0;
      // }
      // run_the_table_of_poisson_binomial_backwards(theta_o, K, y_max, rows_of_a_chunk, table, seeds);
      // return stan::math::var(new node_of_a_function_run_by_chunks<1>(log_prob, o, K, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
