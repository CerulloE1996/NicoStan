#pragma once
//// poisson_binomial_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562), cut PB2 (cdb946f3's 02:1x, agreed): stock's order of stan/math/prim/prob/poisson_binomial_lcdf.hpp, for
//// each count y_t in turn x_t = log_sum_exp(poisson_binomial_log_probs(y_t, theta)) and lcdf += x_t. Each count runs
//// its own recurrence of width y_t + 1 through the trials chunk by chunk (functions/poisson_binomial_lpmf.hpp, PB1's
//// form): Stan's own steps of the table on the numbers, only the row at the start of each chunk kept. With theta of
//// parameters, that count's reverse runs the chunks from the last, each under nested autodiff on the chunk's own
//// nodes: Stan's own steps again, and on the last chunk Stan's own log_sum_exp of the row (the engine's
//// poisson_binomial_log_sum_exp_of_the_row, operations_piece_12.hpp :1149), then grad; each chunk's first row's
//// adjoints are carried to the chunk before. No count of the y's, no skip of a zero seed, no partial by hand. The one
//// body serves cdf (kind 1, exp of the sum: its scale on each count's seed, the forward of every count first) and
//// lccdf of more than one trial (kind 2, log1m_exp of each x_t). Nothing bigger than min(48, chunk_size - 1) is made
//// outside the store of the evaluation made once.
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_log_probs_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>

namespace nico {
namespace chunked_functions {

//// (kind 0: lcdf; kind 1: cdf; kind 2: lccdf with more than one trial)
template <int kind, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_cdfs_by_chunks(const char* function,
                                                             const T_y& y,
                                                             const T_theta& theta) {

      const long K = static_cast<long>(theta.size());
      stan::scalar_seq_view<T_y> y_vec(y);
      //// (stock's max_sz = max(size(y), size_mvt(theta)); one theta vector, so size_mvt(theta) = 1)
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
      const long W = y_max + 1;
      const long trials_of_a_chunk = std::max(1L, rows_of_a_chunk / W);
      //// (cut PB3: a row of W numbers wider than the calculator's rows of a chunk would have to be cut across the row;
      ////  the named stop until that cut exists)
      if (W > rows_of_a_chunk) {
            ::nico::auto_chunking::never_run_unchunked("poisson_binomial cdfs: a row of the table wider than a chunk", W);
      }
      const long n_chunks = (K + trials_of_a_chunk - 1) / trials_of_a_chunk;
      //// (the rooms of the store, taken once before the counts and reused for every count and every chunk, PB1b)
      double* const row = ::nico::auto_chunking::numbers_of_the_evaluation(W);
      double* const first_rows = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, n_chunks) * W);
      double* const adjoint_of_the_row = ::nico::auto_chunking::numbers_of_the_evaluation(W);
      constexpr bool theta_has_vars = !stan::is_constant_all<T_theta>::value;
      double* const partial_of_a_trial = theta_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(std::max(K, 1L)) : nullptr;
      if constexpr (theta_has_vars) {
            for (long i = 0; i < K; i++) partial_of_a_trial[i] = 0.0;
      }
      //// (cut PB4b, as PB3/PB4a: one chunk-sized table and one adjoint buffer made once before the counts loop)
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
      bool theta_is_read = false;
      const auto forward_of_a_count = [&](const long y_t) -> bool {
            const long W_t = y_t + 1;
            for (long j = 0; j < W_t; j++) row[j] = 0.0;
            for (long c = 0; c < n_chunks; c++) {
                  const long s = c * trials_of_a_chunk;
                  const long n = std::min(K - s, trials_of_a_chunk);
                  if (!theta_is_read) fill_the_rows_of(theta_o, theta, s, n);
                  for (long j = 0; j < W_t; j++) first_rows[c * W + j] = row[j];
                  for (long i = s; i < s + n; i++) {
                        const double theta_i = theta_o.value(i);
                        if (!(std::isfinite(theta_i) && theta_i >= 0.0 && theta_i <= 1.0)) return false;
                        const double log_theta_i = stan::math::log(theta_i);
                        const double log1m_theta_i = stan::math::log1m(theta_i);
                        if (i < y_t) row[i + 1] = row[i] + log_theta_i;
                        for (long j = std::min(y_t, i) - 1; j >= 0; j--) {
                              row[j + 1] = stan::math::log_sum_exp(row[j] + log_theta_i, row[j + 1] + log1m_theta_i);
                        }
                        row[0] = row[0] + log1m_theta_i;
                  }
            }
            theta_is_read = true;
            return true;
      };
      const auto x_of_the_row = [&](const long y_t) -> double {
            const double x = stan::math::log_sum_exp(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(row, y_t + 1));
            if constexpr (kind == 2) {
                  return stan::math::log1m_exp(x);
            } else {
                  return x;
            }
      };
      double sum_of_the_counts = 0.0;
      if constexpr (kind == 1) {
            for (long t = 0; t < m; t++) {
                  if (!forward_of_a_count(y_vec[t])) stans_checks_of_poisson_binomial(function, y, theta);
                  sum_of_the_counts += x_of_the_row(y_vec[t]);
            }
      }
      const double scale_of_a_seed = (kind == 1) ? std::exp(sum_of_the_counts) : 1.0;
      if (kind != 1 || theta_has_vars) {
            for (long t = 0; t < m; t++) {
                  const long y_t = y_vec[t];
                  const long W_t = y_t + 1;
                  if (!forward_of_a_count(y_t)) stans_checks_of_poisson_binomial(function, y, theta);
                  const double lse_t = stan::math::log_sum_exp(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(row, W_t));
                  if constexpr (kind == 0) {
                        sum_of_the_counts += lse_t;
                  } else if constexpr (kind == 2) {
                        sum_of_the_counts += stan::math::log1m_exp(lse_t);
                  }
                  if constexpr (theta_has_vars) {
                        if constexpr (pb4_number_callbacks) {
                              //// (cut PB4b: exact rev/fun/log_sum_exp.hpp:75-76 + log1m_exp.hpp:27-28 + scale seeds,
                              ////  then exact PB3/PB4a log_sum_exp_vv_vari + log + log1m reverse callbacks on numbers)
                              const double lse_seed = (kind == 2) ? (-1.0 / std::expm1(-lse_t)) : scale_of_a_seed;
                              for (long j = 0; j < W_t; j++) {
                                    adjoint_of_the_row[j] = lse_seed * std::exp(row[j] - lse_t);
                              }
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
                              const auto place = ::nico::auto_chunking::place_of_the_store_of_the_evaluation();
                              for (long j = 0; j < W_t; j++) adjoint_of_the_row[j] = 0.0;
                              for (long c = n_chunks - 1; c >= 0; c--) {
                                    const long s = c * trials_of_a_chunk;
                                    const long n = std::min(K - s, trials_of_a_chunk);
                                    const bool the_last_chunk = (c == n_chunks - 1);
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
                                          if (the_last_chunk) {
                                                stan::math::var x = ::nico::chunked_var::poisson_binomial_log_sum_exp_of_the_row(cur, static_cast<int>(y_t));
                                                if constexpr (kind == 2) x = stan::math::log1m_exp(x);
                                                if constexpr (kind == 1) return x * scale_of_a_seed;
                                                return x;
                                          }
                                          stan::math::var dotted = 0.0;
                                          for (long j = 0; j < W_t; j++) dotted += adjoint_of_the_row[j] * cur[j];
                                          return dotted;
                                    });
                                    seeded.grad();
                                    for (long q = 0; q < n; q++) partial_of_a_trial[s + q] += theta_v[q].adj();
                                    for (long j = 0; j < W_t; j++) adjoint_of_the_row[j] = first[j].adj();
                              }
                              ::nico::auto_chunking::back_to_the_place(place);
                        }
                  }
            }
      }
      if constexpr (theta_has_vars) {
            for (long i = 0; i < K; i++) theta_o.take_the_partial(i, partial_of_a_trial[i]);
      }
      const double value = (kind == 1) ? scale_of_a_seed : sum_of_the_counts;
      //// (theta of data: stock's return_type_t is a number, so the number; theta of parameters: the one node)
      if constexpr (theta_has_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, K, rows_of_a_chunk));
      } else {
            return value;
      }

}

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lcdf_by_chunks(const T_y& y,
                                                             const T_theta& theta) {

      static constexpr const char* function = "poisson_binomial_lcdf";
      NICO_AGENT_2_ENTERED(function);
      return poisson_binomial_cdfs_by_chunks<0>(function, y, theta);
      //// (the table body before cut PB2, one table for the largest count and the seeds of its last row by hand, kept)
      // const long K = static_cast<long>(theta.size());
      // stan::scalar_seq_view<T_y> y_vec(y);
      // const long m = std::max<long>(static_cast<long>(stan::math::size(y)), 1L);
      // long y_max = 0;
      // for (long t = 0; t < m; t++) {
      //       const long y_t = y_vec[t];
      //       if (y_t < 0 || y_t > K) stans_checks_of_poisson_binomial(function, y, theta);
      //       y_max = std::max(y_max, y_t);
      // }
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(std::max(K, 1L));
      // operand_run_by_chunks& theta_o = o[0];
      // double* table = ::nico::auto_chunking::numbers_of_the_evaluation((K + 1) * (y_max + 1));
      // if (fill_the_table_of_poisson_binomial(theta_o, theta, K, y_max, rows_of_a_chunk, table) == false) {
      //       stans_checks_of_poisson_binomial(function, y, theta);
      // }
      // double* L = ::nico::auto_chunking::numbers_of_the_evaluation(m);
      // double lcdf = 0.0;
      // for (long t = 0; t < m; t++) {
      //       L[t] = log_sum_exp_of_the_last_row(table, K, y_vec[t], y_max);
      //       lcdf += L[t];
      // }
      // double* seeds = ::nico::auto_chunking::numbers_of_the_evaluation(y_max + 1);
      // for (long j = 0; j <= y_max; j++) seeds[j] = 0.0;
      // for (long t = 0; t < m; t++) {
      //       const long y_t = y_vec[t];
      //       for (long j = 0; j <= y_t; j++) seeds[j] += std::exp(number_of_the_table(table, K, j, y_max) - L[t]);
      // }
      // run_the_table_of_poisson_binomial_backwards(theta_o, K, y_max, rows_of_a_chunk, table, seeds);
      // return stan::math::var(new node_of_a_function_run_by_chunks<1>(lcdf, o, K, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
