#pragma once
//// poisson_binomial_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/poisson_binomial_lccdf.hpp, in its order: for each count y_t,
//// log1m_exp of log_sum_exp of the last row of Stan's table poisson_binomial_log_probs(y_t, theta), added up over the
//// counts; one trial alone (K = 1) as Stan takes it, log(theta) for a count 0 and minus infinity for a count 1. The
//// table is made once for the largest count (a count's numbers are the same in it: column j of the table reads only
//// columns j and below), from the store of the evaluation made once, the trials chunk by chunk
//// (functions/poisson_binomial_log_probs_by_chunks.hpp). The gradient: log1m_exp's derivative -1 / expm1(-L_t) times
//// Stan's log_sum_exp derivatives, exp(alpha(K, j) - L_t) for j <= y_t, added over the counts, are the seeds of the
//// last row; the table run backwards gives each trial's partial. The one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_log_probs_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_lcdf.hpp>

//// (agent 095, 25 Nov: the body of before the A1 fix, which wrote its own partials (stock has none), kept unused;
////  never defined, so never compiled. The body run now is below it)
#ifdef NICOSTAN_THE_HAND_PARTIALS_BODY_BEFORE_THE_A1_FIX_OF_25_NOV
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lccdf_by_chunks(const T_y& y,
                                                              const T_theta& theta) {

      static constexpr const char* function = "poisson_binomial_lccdf";
      NICO_AGENT_2_ENTERED(function);
      const long K = static_cast<long>(theta.size());
      stan::scalar_seq_view<T_y> y_vec(y);
      const long m = std::max<long>(static_cast<long>(stan::math::size(y)), 1L);
      //// (the counts in Stan's bounds, [0, K]; the largest count)
      long y_max = 0;
      for (long t = 0; t < m; t++) {
            const long y_t = y_vec[t];
            if (y_t < 0 || y_t > K) stans_checks_of_poisson_binomial(function, y, theta);
            y_max = std::max(y_max, y_t);
      }
      const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(std::max(K, 1L));
      //// (operand 0: theta, K rows)
      operand_run_by_chunks o[1] = {operand_of(theta, K)};
      operand_run_by_chunks& theta_o = o[0];
      if (K == 1) {
            //// (Stan's one trial: log(theta) for each count 0, minus infinity for a count 1; the partial, Stan's log
            ////  derivative, the number of counts 0 over theta)
            fill_the_rows_of(theta_o, theta, 0, 1);
            const double theta_0 = theta_o.value(0);
            if (!(std::isfinite(theta_0) && theta_0 >= 0.0 && theta_0 <= 1.0)) {
                  stans_checks_of_poisson_binomial(function, y, theta);
            }
            double lccdf = 0.0;
            double counts_of_0 = 0.0;
            for (long t = 0; t < m; t++) {
                  if (y_vec[t] == 0) {
                        lccdf += std::log(theta_0);
                        counts_of_0 += 1.0;
                  } else {
                        lccdf -= stan::math::INFTY;
                  }
            }
            theta_o.take_the_partial(0, counts_of_0 / theta_0);
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(lccdf, o, K, rows_of_a_chunk));
      }
      double* table = ::nico::auto_chunking::numbers_of_the_evaluation((K + 1) * (y_max + 1));
      if (!fill_the_table_of_poisson_binomial(theta_o, theta, K, y_max, rows_of_a_chunk, table)) {
            stans_checks_of_poisson_binomial(function, y, theta);
      }
      //// (Stan's sum over the counts of log1m_exp of log_sum_exp of the last row)
      double* L = ::nico::auto_chunking::numbers_of_the_evaluation(m);
      double lccdf = 0.0;
      for (long t = 0; t < m; t++) {
            L[t] = log_sum_exp_of_the_last_row(table, K, y_vec[t], y_max);
            lccdf += stan::math::log1m_exp(L[t]);
      }
      //// (the seeds of the last row: log1m_exp's derivative, -1 / expm1(-L_t), times Stan's log_sum_exp derivatives)
      double* seeds = ::nico::auto_chunking::numbers_of_the_evaluation(y_max + 1);
      for (long j = 0; j <= y_max; j++) seeds[j] = 0.0;
      for (long t = 0; t < m; t++) {
            const long y_t = y_vec[t];
            const double weight = -1.0 / std::expm1(-L[t]);
            for (long j = 0; j <= y_t; j++) {
                  seeds[j] += weight * std::exp(number_of_the_table(table, K, j, y_max) - L[t]);
            }
      }
      run_the_table_of_poisson_binomial_backwards(theta_o, K, y_max, rows_of_a_chunk, table, seeds);
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(lccdf, o, K, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif

//// (agent 095, 25 Nov, A1 fix of #3's scan 21:4x: stock's poisson_binomial_lccdf has no partials of its own; its
////  gradient is Stan's autodiff through poisson_binomial_log_probs, log_sum_exp, log1m_exp (and log for one trial) and
////  the adds of lccdf. So the body below runs those same Stan calls in stock's order, the counts chunk by chunk, and no
////  partial is written here. Each call is made outside a chunk, so poisson_binomial_log_probs and log_sum_exp take
////  their own chunked routes when their sizes are more than min(50, chunk_size))
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lccdf_by_chunks(const T_y& y,
                                                              const T_theta& theta) {

      static constexpr const char* function = "poisson_binomial_lccdf";
      using T_return = stan::return_type_t<T_theta>;
      using T_value = stan::value_type_t<T_theta>;
      const long K = static_cast<long>(theta.size());
      //// (stock: size_mvt(theta) is 1 for one column, so no consistent-sizes check; max_sz = max(size(y), 1))
      stan::scalar_seq_view<T_y> y_vec(y);
      const long max_sz = std::max<long>(static_cast<long>(stan::math::size(y)), 1L);
      //// (cut PB2: more than one trial, stock's x_t = log1m_exp(log_sum_exp(poisson_binomial_log_probs(y_t, theta))) for
      ////  each count in turn, the one body of functions/poisson_binomial_lcdf.hpp, kind 2, which runs stock's checks)
      if (K != 1) {
            return poisson_binomial_cdfs_by_chunks<2>(function, y, theta);
      }
      //// (stock's checks, for every count: y in [0, K], theta finite, theta in [0, 1]; the counts read in place, theta
      ////  chunk by chunk on its values; a failure: stock's own checks in stock's order throw stock's message)
      for (long i = 0; i < max_sz; i++) {
            const long y_i = y_vec[i];
            if (y_i < 0 || y_i > K) stans_checks_of_poisson_binomial(function, y, theta);
      }
      const long rows_of_theta = rows_of_a_chunk_by_the_calculator(std::max(K, 1L), bytes_of_a_row_of<T_theta>());
      operand_run_by_chunks theta_o = operand_of(theta, K);
      bool every_theta_checks = true;
      for (long s = 0; s < K; s += rows_of_theta) {
            const long m = std::min(K - s, rows_of_theta);
            fill_the_rows_of(theta_o, theta, s, m);
            for (long k = s; k < s + m; k++) {
                  const double theta_k = theta_o.value(k);
                  every_theta_checks = every_theta_checks && std::isfinite(theta_k) && theta_k >= 0.0 && theta_k <= 1.0;
            }
      }
      if (!every_theta_checks) stans_checks_of_poisson_binomial(function, y, theta);
      //// (stock: return_type_t<T_theta> lccdf = 0.0, then for every count, in order)
      //// (cut NT1-F2: size the live nested count loop via the calculator so NT1 measures and bounds it)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(max_sz, 16L);
      //// (agent 095, 22:0x, Enzo's words via #2: "Stan's own calls under nested autodiff, with the inside_the_engine
      ////  guard held for the chunk". One trial (K = 1): each chunk of counts runs stock's lccdf += log(theta[0]) (count
      ////  0) or lccdf -= INFTY on a fresh var of theta[0] under nested autodiff; the adjoint Stan's own reverse gives it
      ////  is copied out of the nested tape and added over the chunks, the partial of the one node. No partial is derived
      ////  by hand. Many trials (K > 1): each count's calls below are made on the main tape, outside a chunk, so that
      ////  poisson_binomial_log_probs and log_sum_exp take their own chunked routes (with their own partials); under
      ////  nested autodiff they could not, and stock's whole table of K trials would run)
      if constexpr (stan::is_var<T_value>::value) {
            if (K == 1) {
                  operand_run_by_chunks o[1] = {theta_o};
                  fill_the_rows_of(o[0], theta, 0, 1);
                  o[0].partials[0] = 0.0;
                  double value = 0.0;
                  //// (cut PBL3: exact Stan rev/fun/log.hpp callback on doubles for K == 1, zero nested_rev_autodiff.
                  ////  Original nested_rev_autodiff loop preserved below)
                  if constexpr (true) {
                        const double theta_0 = o[0].value(0);
                        const double log_theta_0 = std::log(theta_0);
                        const double inv_theta_0 = 1.0 / theta_0;
                        for (long s = 0; s < max_sz; s += rows_of_a_chunk) {
                              const long m = std::min(max_sz - s, rows_of_a_chunk);
                              for (long i = s; i < s + m; i++) {
                                    if (y_vec[i] == 0) {
                                          value += log_theta_0;
                                          o[0].partials[0] += inv_theta_0;
                                    } else {
                                          value -= stan::math::INFTY;
                                    }
                              }
                        }
                        return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, 1, 1));
                  }
                  for (long s = 0; s < max_sz; s += rows_of_a_chunk) {
                        const long m = std::min(max_sz - s, rows_of_a_chunk);
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        const stan::math::var theta_0_of_the_chunk(o[0].value(0));
                        stan::math::var lccdf_of_the_chunk
                            = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                                    stan::math::var lccdf_rows(0.0);
                                    for (long i = s; i < s + m; i++) {
                                          if (y_vec[i] == 0) {
                                                lccdf_rows += stan::math::log(theta_0_of_the_chunk);
                                          } else {
                                                lccdf_rows -= stan::math::INFTY;
                                          }
                                    }
                                    return lccdf_rows;
                              });
                        value += lccdf_of_the_chunk.val();
                        lccdf_of_the_chunk.grad();
                        o[0].partials[0] += theta_0_of_the_chunk.adj();
                  }
                  return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, 1, 1));
            }
      }
      T_return lccdf = 0.0;
      for (long s = 0; s < max_sz; s += rows_of_a_chunk) {
            const long m = std::min(max_sz - s, rows_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  if (K == 1) {
                        //// (stock: one trial: lccdf += log(theta_vec[i][0]) for a count 0, else lccdf -= INFTY)
                        if (y_vec[i] == 0) {
                              if (theta_o.reads_the_block) {
                                    ::nico::auto_chunking::never_run_unchunked(
                                        "poisson_binomial_lccdf (theta is a read of the nuisance block: it has no vars for "
                                        "Stan's own calls)",
                                        max_sz);
                              }
                              const T_value theta_0 = [&]() -> T_value {
                                    if constexpr (stan::is_var<T_value>::value) {
                                          if (theta_o.vars != nullptr) return theta_o.vars[0];
                                          if (theta_o.of_operand != nullptr) {
                                                return var_of_an_element_of_an_elementwise(theta_o, 0);
                                          }
                                          return stan::math::var(theta_o.nodes[0]);
                                    } else {
                                          return theta_o.value(0);
                                    }
                              }();
                              lccdf += stan::math::log(theta_0);
                        } else {
                              lccdf -= stan::math::INFTY;
                        }
                  } else {
                        //// (stock: auto x = log1m_exp(log_sum_exp(poisson_binomial_log_probs(y_vec[i], theta_vec[i])));
                        ////  lccdf += x)
                        auto x = stan::math::log1m_exp(
                            stan::math::log_sum_exp(stan::math::poisson_binomial_log_probs(y_vec[i], theta)));
                        lccdf += x;
                  }
            }
      }
      return lccdf;

}

}  // namespace chunked_functions
}  // namespace nico
