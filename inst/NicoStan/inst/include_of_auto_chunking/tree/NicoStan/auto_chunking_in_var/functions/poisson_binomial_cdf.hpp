#pragma once
//// poisson_binomial_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/poisson_binomial_cdf.hpp, in its order: lcdf, for each count y_t
//// log_sum_exp of the last row of Stan's table poisson_binomial_log_probs(y_t, theta), added up over the counts; the
//// cdf exp(lcdf). The table is made once for the largest count (a count's numbers are the same in it: column j of the
//// table reads only columns j and below), from the store of the evaluation made once, the trials chunk by chunk
//// (functions/poisson_binomial_log_probs_by_chunks.hpp). The gradient: exp's derivative exp(lcdf) times Stan's
//// log_sum_exp derivatives, exp(alpha(K, j) - L_t) for j <= y_t, added over the counts, are the seeds of the last row;
//// the table run backwards gives each trial's partial. The one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_log_probs_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_lcdf.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_cdf_by_chunks(const T_y& y,
                                                            const T_theta& theta) {

      static constexpr const char* function = "poisson_binomial_cdf";
      NICO_AGENT_2_ENTERED(function);
      //// (cut PB2: stock's exp(lcdf), each count's x_t in stock's order, exp's derivative on each count's seed; the one
      ////  body of functions/poisson_binomial_lcdf.hpp, kind 1)
      return poisson_binomial_cdfs_by_chunks<1>(function, y, theta);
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
      // const double cdf = std::exp(lcdf);
      // double* seeds = ::nico::auto_chunking::numbers_of_the_evaluation(y_max + 1);
      // for (long j = 0; j <= y_max; j++) seeds[j] = 0.0;
      // for (long t = 0; t < m; t++) {
      //       const long y_t = y_vec[t];
      //       for (long j = 0; j <= y_t; j++) seeds[j] += cdf * std::exp(number_of_the_table(table, K, j, y_max) - L[t]);
      // }
      // run_the_table_of_poisson_binomial_backwards(theta_o, K, y_max, rows_of_a_chunk, table, seeds);
      // return stan::math::var(new node_of_a_function_run_by_chunks<1>(cdf, o, K, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
