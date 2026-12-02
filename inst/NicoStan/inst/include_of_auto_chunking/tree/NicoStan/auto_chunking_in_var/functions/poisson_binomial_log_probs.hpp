#pragma once
//// poisson_binomial_log_probs(y, theta) of one count y and a vector theta of K trials, chunk by chunk (the one design,
//// his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own table of
//// stan/math/prim/fun/poisson_binomial_log_probs.hpp lines 25-54 (alpha(i, j), the log probability of j successes in
//// the first i trials, made by Stan's log1m, log and log_mix steps), run by the table's own forward and backward of
//// functions/poisson_binomial_log_probs_by_chunks.hpp (fill_the_table_of_poisson_binomial and
//// run_the_table_of_poisson_binomial_backwards, used as they are), the trials chunk by chunk. The result is the last
//// row's y + 1 numbers, alpha.col(K) of Stan's body: its values and adjoints in the store of the evaluation made once,
//// the caller's column filled in by reference with a handle onto them. One node, made before the result is filled in:
//// its reverse runs the table backwards from the result's adjoints (the seeds of the last row) and adds each trial's
//// partial into theta, chunk by chunk. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_log_probs_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/log1m.hpp>
#include <stan/math/rev/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <algorithm>
#include <cmath>
#include <new>
#include <utility>
//// A1 (#2's ruling 21:44 and its design of 21:5x; the text above is of before it, its node and route kept below,
//// never compiled). Stock's poisson_binomial_log_probs has no partials of its own: it makes log(theta), log1m(theta)
//// and the table alpha(i, j) by operator+ and log_sum_exp, and its gradient is Stan's own autodiff through them. Here:
//// - forward, the trials chunk by chunk: stock's own calls on numbers (stan::math::log, log1m, log_sum_exp and +, as
////   stock's vars compute their values), one row of y + 1 numbers carried through the chunk; only each chunk's
////   boundary row (the table's row at the chunk's first trial, and the last row, the result) is kept, in the store of
////   the evaluation made once;
//// - reverse, the chunks from the last: under one nested_rev_autodiff, the chunk's input boundary row as new vars of
////   its kept numbers, its trials' theta as new vars, then stock's own calls on vars in stock's order (log(theta),
////   log1m(theta), then each trial's alpha(i + 1, 0) = alpha(i, 0) + log1m_theta, alpha(i + 1, j + 1) =
////   log_sum_exp(alpha(i, j) + log_theta, alpha(i, j + 1) + log1m_theta), alpha(i + 1, i + 1) = alpha(i, i) +
////   log_theta); the chunk's output row seeded with the adjoints from the chunk after it (the result's adjoints for the
////   last chunk), Stan's grad on the nested tape, each theta var's adjoint added into theta, and the input row's
////   adjoints passed to the chunk before it. Stan's own tape makes every derivative; no partial is written here.
//// The rows of vars and the chunk's vars of theta sit in the store of the evaluation (taken once in the forward); the
//// varis of a chunk live on the nested tape, given back at the end of each chunk. Nothing bigger than
//// min(50, chunk_size) is made outside the store. Stock's poisson_binomial_log_probs makes no checks of its own (its
//// log1m throws Stan's own message for a trial above 1), so none is added here.

namespace nico {
namespace chunked_functions {

class node_of_poisson_binomial_log_probs_by_checkpoints final : public stan::math::vari {

public:
      operand_run_by_chunks theta_;
      const double* boundary_rows_;
      const double* result_adjoints_;
      double* seeds_;
      stan::math::var* row_in_;
      stan::math::var* row_a_;
      stan::math::var* row_b_;
      stan::math::var* theta_vars_;
      stan::math::var* log_theta_vars_;
      stan::math::var* log1m_theta_vars_;
      const long K_;
      const long y_;
      const long rows_of_a_chunk_;
      //// (cut NT4: the forward calculator call's site, reopened in chain() so the reverse nested scopes charge it)
      const std::uintptr_t forward_nt1_site_;
      //// (cut PB3: one chunk-sized table and two adjoint buffers made once in forward, reused every chunk in chain())
      double* const chunk_table_;
      double* const adj_buf_;

      node_of_poisson_binomial_log_probs_by_checkpoints(const operand_run_by_chunks& theta,
                                                        const double* boundary_rows,
                                                        const double* result_adjoints,
                                                        double* seeds,
                                                        stan::math::var* row_in,
                                                        stan::math::var* row_a,
                                                        stan::math::var* row_b,
                                                        stan::math::var* theta_vars,
                                                        stan::math::var* log_theta_vars,
                                                        stan::math::var* log1m_theta_vars,
                                                        const long K,
                                                        const long y,
                                                        const long rows_of_a_chunk,
                                                        const std::uintptr_t forward_nt1_site,
                                                        double* const chunk_table,
                                                        double* const adj_buf)
          : stan::math::vari(0.0),
            theta_(theta),
            boundary_rows_(boundary_rows),
            result_adjoints_(result_adjoints),
            seeds_(seeds),
            row_in_(row_in),
            row_a_(row_a),
            row_b_(row_b),
            theta_vars_(theta_vars),
            log_theta_vars_(log_theta_vars),
            log1m_theta_vars_(log1m_theta_vars),
            K_(K),
            y_(y),
            rows_of_a_chunk_(rows_of_a_chunk),
            forward_nt1_site_(forward_nt1_site),
            chunk_table_(chunk_table),
            adj_buf_(adj_buf) {}

      void chain() final {

            for (long j = 0; j <= y_; j++) seeds_[j] = result_adjoints_[j];
            const long chunks = (K_ + rows_of_a_chunk_ - 1) / rows_of_a_chunk_;
            constexpr bool pb3_number_callbacks = true;
            if constexpr (pb3_number_callbacks) {
                  //// (cut PB3: Stan's exact log_sum_exp_vv_vari, log, and log1m callbacks per checkpointed chunk on numbers)
                  const long stride = y_ + 1;
                  double* adj_next = seeds_;
                  double* adj_prev = adj_buf_;
                  for (long c = chunks - 1; c >= 0; c--) {
                        const long s = c * rows_of_a_chunk_;
                        const long m = std::min(K_ - s, rows_of_a_chunk_);
                        const long top_in = std::min(s, y_);
                        const double* const in = boundary_rows_ + c * stride;
                        for (long j = 0; j <= top_in; j++) chunk_table_[j] = in[j];
                        for (long t = 0; t < m; t++) {
                              const long i = s + t;
                              const double theta_i = theta_.value(i);
                              const double log_theta_i = stan::math::log(theta_i);
                              const double log1m_theta_i = stan::math::log1m(theta_i);
                              const double* const prev = chunk_table_ + t * stride;
                              double* const next = chunk_table_ + (t + 1) * stride;
                              next[0] = prev[0] + log1m_theta_i;
                              const long last = std::min(y_, i);
                              for (long j = 0; j < last; j++) {
                                    next[j + 1] = stan::math::log_sum_exp(prev[j] + log_theta_i, prev[j + 1] + log1m_theta_i);
                              }
                              if (i < y_) next[i + 1] = prev[i] + log_theta_i;
                        }
                        for (long t = m - 1; t >= 0; t--) {
                              const long i = s + t;
                              const double theta_i = theta_.value(i);
                              const double log_theta_i = stan::math::log(theta_i);
                              const double log1m_theta_i = stan::math::log1m(theta_i);
                              const double* const prev = chunk_table_ + t * stride;
                              const long last = std::min(y_, i);
                              for (long j = 0; j <= last; j++) adj_prev[j] = 0.0;
                              double adj_log_theta = 0.0;
                              double adj_log1m_theta = 0.0;
                              if (i < y_) {
                                    const double g = adj_next[i + 1];
                                    adj_prev[i] += g;
                                    adj_log_theta += g;
                              }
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
                              theta_.add_to_the_adjoint(i, adj_log_theta / theta_i + adj_log1m_theta / (theta_i - 1.0));
                              std::swap(adj_next, adj_prev);
                        }
                        for (long j = top_in + 1; j <= y_; j++) adj_next[j] = 0.0;
                  }
                  return;
            }
            //// (cut NT4: reopen the forward calculator slot for the reverse nested chunks, putting the caller's back on exit)
            const the_callers_open_calculator_slot_kept nt4_slot(forward_nt1_site_, rows_of_a_chunk_);
            for (long c = chunks - 1; c >= 0; c--) {
                  const long s = c * rows_of_a_chunk_;
                  const long m = std::min(K_ - s, rows_of_a_chunk_);
                  const long top_in = std::min(s, y_);
                  const long top_out = std::min(s + m, y_);
                  const double* const in = boundary_rows_ + c * (y_ + 1);
                  //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  ::nico::chunked_var::stans_own_body([&]() -> double {
                        for (long j = 0; j <= top_in; j++) {
                              new (&row_in_[j]) stan::math::var(in[j]);
                              new (&row_a_[j]) stan::math::var(row_in_[j]);
                        }
                        //// (stock: log(theta), then log1m(theta), then the table)
                        for (long t = 0; t < m; t++) new (&theta_vars_[t]) stan::math::var(theta_.value(s + t));
                        for (long t = 0; t < m; t++) new (&log_theta_vars_[t]) stan::math::var(stan::math::log(theta_vars_[t]));
                        for (long t = 0; t < m; t++) {
                              new (&log1m_theta_vars_[t]) stan::math::var(stan::math::log1m(theta_vars_[t]));
                        }
                        stan::math::var* prev = row_a_;
                        stan::math::var* next = row_b_;
                        for (long t = 0; t < m; t++) {
                              const long i = s + t;
                              //// (no success in i + 1 trials)
                              new (&next[0]) stan::math::var(prev[0] + log1m_theta_vars_[t]);
                              //// (0 < j < i successes in i trials)
                              const long last = std::min(y_, i);
                              for (long j = 0; j < last; j++) {
                                    new (&next[j + 1]) stan::math::var(stan::math::log_sum_exp(
                                        prev[j] + log_theta_vars_[t], prev[j + 1] + log1m_theta_vars_[t]));
                              }
                              //// (i successes in i trials)
                              if (i < y_) new (&next[i + 1]) stan::math::var(prev[i] + log_theta_vars_[t]);
                              std::swap(prev, next);
                        }
                        //// (the chunk's output element, seeded from the chunk after it, then Stan's grad on the nested tape)
                        for (long j = 0; j <= top_out; j++) prev[j].vi_->adj_ = seeds_[j];
                        stan::math::grad();
                        return 0.0;
                  });
                  for (long t = 0; t < m; t++) theta_.add_to_the_adjoint(s + t, theta_vars_[t].adj());
                  for (long j = 0; j <= y_; j++) seeds_[j] = (j <= top_in) ? row_in_[j].adj() : 0.0;
            }

      }

};

template <typename R, typename T_theta>
inline void poisson_binomial_log_probs_by_chunks(R& result,
                                                 const int y,
                                                 const T_theta& theta) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(theta.size());
      const long y_max = static_cast<long>(y);
      //// (cut MW2-10: size the checkpoint loop via the calculator so bytes_of_one_chunk governs it uniformly)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(K);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, 24L + std::max(1L, y_max) * 8L);
      //// (cut NT4: keep this forward calculator site so chain()'s nested scopes charge it before the seal)
      std::uintptr_t forward_nt1_site = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (!chain.is_sealed && chain.nt1_table != nullptr && chain.nt1_open_call >= 0
                && chain.nt1_open_call < chain.nt1_capacity) {
                  forward_nt1_site = chain.nt1_table[3 * chain.nt1_open_call];
            }
      }
      const long chunks = (K + rows_of_a_chunk - 1) / rows_of_a_chunk;
      //// (cut PB2: the reverse reads theta's values and adds to its nodes, never its partials: kind 1 for parameters, kind 3
      ////  for numbers, so no K-long partials store)
      operand_run_by_chunks theta_o = operand_of_a_function_of_a_pair(theta, K);
      //// (the boundary checkpoints: the table's slice at each chunk's first trial, and its last slice, y_max + 1 numbers each)
      double* const boundary_rows = ac::numbers_of_the_evaluation((chunks + 1) * (y_max + 1));
      boundary_rows[0] = 0.0;
      for (long c = 0; c < chunks; c++) {
            const long s = c * rows_of_a_chunk;
            const long m = std::min(K - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            const double* const in = boundary_rows + c * (y_max + 1);
            double* const row = boundary_rows + (c + 1) * (y_max + 1);
            for (long j = 0; j <= std::min(s, y_max); j++) row[j] = in[j];
            for (long t = 0; t < m; t++) {
                  const long i = s + t;
                  const double theta_i = theta_o.value(i);
                  const double log_theta_i = stan::math::log(theta_i);
                  const double log1m_theta_i = stan::math::log1m(theta_i);
                  //// (stock's three steps of trial i, the slice updated in place from its end so each step reads slice i)
                  if (i < y_max) row[i + 1] = row[i] + log_theta_i;
                  for (long j = std::min(y_max, i) - 1; j >= 0; j--) {
                        row[j + 1] = stan::math::log_sum_exp(row[j] + log_theta_i, row[j + 1] + log1m_theta_i);
                  }
                  row[0] = row[0] + log1m_theta_i;
            }
      }
      const double* const values = boundary_rows + chunks * (y_max + 1);
      double* const adjoints = ac::numbers_of_the_evaluation(y_max + 1);
      for (long j = 0; j <= y_max; j++) adjoints[j] = 0.0;
      double* const seeds = ac::numbers_of_the_evaluation(y_max + 1);
      double* const chunk_table = ac::numbers_of_the_evaluation((rows_of_a_chunk + 1) * (y_max + 1));
      double* const adj_buf = ac::numbers_of_the_evaluation(y_max + 1);
      stan::math::var* const row_in = nullptr;
      stan::math::var* const row_a = nullptr;
      stan::math::var* const row_b = nullptr;
      stan::math::var* const theta_vars = nullptr;
      stan::math::var* const log_theta_vars = nullptr;
      stan::math::var* const log1m_theta_vars = nullptr;
      // (void)(new node_of_poisson_binomial_log_probs_by_checkpoints(theta_o, boundary_rows, adjoints, seeds, row_in, row_a,
      //                                                              row_b, theta_vars, log_theta_vars, log1m_theta_vars, K,
      //                                                              y_max, rows_of_a_chunk));
      (void)(new node_of_poisson_binomial_log_probs_by_checkpoints(theta_o, boundary_rows, adjoints, seeds, row_in, row_a,
                                                                   row_b, theta_vars, log_theta_vars, log1m_theta_vars, K,
                                                                   y_max, rows_of_a_chunk, forward_nt1_site, chunk_table,
                                                                   adj_buf));
      hold_the_result_over_two_stores(result, values, adjoints, y_max + 1, 1);

}

#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand reverse of before #2's A1 ruling of 21:44: its node and route, kept, never compiled)
class node_of_poisson_binomial_log_probs_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks theta_;
      double* table_;
      const double* result_adjoints_;
      const long K_;
      const long y_;
      const long rows_of_a_chunk_;

      node_of_poisson_binomial_log_probs_run_by_chunks(const operand_run_by_chunks& theta,
                                                       double* table,
                                                       const double* result_adjoints,
                                                       const long K,
                                                       const long y,
                                                       const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            theta_(theta),
            table_(table),
            result_adjoints_(result_adjoints),
            K_(K),
            y_(y),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            run_the_table_of_poisson_binomial_backwards(theta_, K_, y_, rows_of_a_chunk_, table_, result_adjoints_);
            for (long s = 0; s < K_; s += rows_of_a_chunk_) {
                  const long e = std::min(K_, s + rows_of_a_chunk_);
                  for (long i = s; i < e; i++) theta_.add_to_the_adjoint(i, theta_.partials[i]);
            }

      }

};

#endif

template <typename T_theta>
inline bool poisson_binomial_log_probs_runs_by_chunks(const int y,
                                                      const T_theta& theta) {

      if constexpr (poisson_binomial_log_probs_has_a_chunked_route<T_theta>::value) {
            const long K = static_cast<long>(theta.size());
            return K > 0 && y >= 0 && y <= K && runs_by_chunks_at_or_above_min_of_50_and_chunk_size(std::max(K, static_cast<long>(y) + 1))
                   && rows_are_read_by_chunks(theta);
      } else {
            return false;
      }

}

#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the route of before #2's A1 ruling of 21:44, kept, never compiled)
template <typename R, typename T_theta>
inline void poisson_binomial_log_probs_by_chunks(R& result,
                                                 const int y,
                                                 const T_theta& theta) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(theta.size());
      const long y_max = static_cast<long>(y);
      //// (cut MW2-10: size the checkpoint loop via the calculator so bytes_of_one_chunk governs it uniformly)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(K);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, 24L + std::max(1L, y_max) * 8L);
      operand_run_by_chunks theta_o = operand_of(theta, K);
      double* const table = ac::numbers_of_the_evaluation((K + 1) * (y_max + 1));
      if (!fill_the_table_of_poisson_binomial(theta_o, theta, K, y_max, rows_of_a_chunk, table)) {
            //// (a trial out of [0, 1] or not finite: Stan's own checks throw its message)
            stans_checks_of_poisson_binomial("poisson_binomial_log_probs", y, theta);
      }
      double* const values = ac::numbers_of_the_evaluation(y_max + 1);
      double* const adjoints = ac::numbers_of_the_evaluation(y_max + 1);
      for (long j = 0; j <= y_max; j++) {
            values[j] = number_of_the_table(table, K, j, y_max);
            adjoints[j] = 0.0;
      }
      (void)(new node_of_poisson_binomial_log_probs_run_by_chunks(theta_o, table, adjoints, K, y_max, rows_of_a_chunk));
      hold_the_result_over_two_stores(result, values, adjoints, y_max + 1, 1);

}
#endif

}  // namespace chunked_functions
}  // namespace nico
