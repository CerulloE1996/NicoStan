#pragma once
//// categorical_logit_lpmf of N outcomes, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/categorical_logit_lpmf.hpp (the
//// std::vector<int> outcomes overload). The K-vector's own Stan computation, log_softmax(beta), is done once for the
//// call as Stan does it; the N rows (row i: log_softmax(beta)[ns[i] - 1]) run chunk by chunk into the store of the
//// evaluation made once instead of Stan's results vector of N vars and its sum. The one node's reverse adds the adjoint
//// times each row's partial (1, as Stan's sum) into that row's log_softmax var, chunk by chunk; log_softmax's own
//// reverse then takes it to beta, as in Stan. Nothing bigger than min(50, chunk_size) is made for the N rows.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/categorical_logit_lpmf_declared.hpp>

//// (agent 095, 25 Nov: the body of before the A1 fix, which wrote its own partials (stock has none), kept unused;
////  never defined, so never compiled. The body run now is below it)
#ifdef NICOSTAN_THE_HAND_PARTIALS_BODY_BEFORE_THE_A1_FIX_OF_25_NOV
namespace nico {
namespace chunked_functions {

//// (cut CT2: O(K) histogram-count vari node for categorical_logit_lpmf: replaces O(R) row_o.nodes store & O(R) reverse
////  loop with O(K) category counts in log_softmax_o_.partials, skipping unobserved categories; does not skip on c09_seeded_pass)
class node_of_categorical_logit_counts final : public stan::math::vari {

public:
      const operand_run_by_chunks log_softmax_o_;
      const long K_;

      node_of_categorical_logit_counts(const double value,
                                       const operand_run_by_chunks& log_softmax_o,
                                       const long K)
          : stan::math::vari(value), log_softmax_o_(log_softmax_o), K_(K) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            for (long k = 0; k < K_; k++) {
                  const double cnt = log_softmax_o_.partials[k];
                  if (cnt > 0.0) {
                        log_softmax_o_.add_to_the_adjoint(k, seed * cnt);
                  }
            }

      }

};

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> categorical_logit_lpmf_by_chunks(const std::vector<int>& ns,
                                                             const T_prob& beta) {

      using stan::math::log_softmax;
      // using stan::math::to_ref;
      static constexpr const char* function = "categorical_logit_lpmf";
      const long R = static_cast<long>(ns.size());
      const long K = static_cast<long>(beta.size());
      //// (the K-vector's own Stan computation, once for the call, as Stan: to_ref(log_softmax(beta_ref)); log_softmax
      ////  of a column of vars is already a plain column of K vars (K no more than min(50, chunk_size), the wiring's
      ////  gate), so Stan's to_ref is a no-op there and is left out)
      // auto log_softmax_beta = to_ref(log_softmax(beta));
      const auto log_softmax_beta = log_softmax(beta);
      //// (a row reads its outcome in place, data, and its log_softmax var's node and adjoint: the calculator's bytes of
      ////  a column of numbers and of a column of vars)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<std::vector<int>>()
          + bytes_of_a_row_of<Eigen::Matrix<stan::math::var, -1, 1>>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: row i's var, log_softmax(beta)[ns[i] - 1], a column of vars whose nodes and partials sit in the
      ////  store of the evaluation, taken once, as operand_of takes a column of vars)
      operand_run_by_chunks o[1];
      operand_run_by_chunks& row_o = o[0];
      row_o.is_a_column = true;
      row_o.has_vars = true;
      row_o.partials = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
      row_o.nodes = reinterpret_cast<stan::math::vari**>(::nico::auto_chunking::numbers_of_the_evaluation(R));
      const int* const outcome_of_a_row = ns.data();
      double sum_of_the_rows = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const int n_i = outcome_of_a_row[i];
                  //// (Stan's check: the outcome in [1, K])
                  const bool in_support = n_i >= 1 && n_i <= K;
                  every_row_checks = every_row_checks && in_support;
                  const long k = in_support ? static_cast<long>(n_i - 1) : 0;
                  //// (Stan: results[i] = log_softmax_beta(ns[i] - 1); return sum(results))
                  const stan::math::var& log_softmax_beta_k = log_softmax_beta.coeff(k);
                  row_o.nodes[i] = log_softmax_beta_k.vi_;
                  sum_of_the_rows += log_softmax_beta_k.val();
                  // row_o.take_the_partial(i, 1.0);
            }
            //// (Stan's sum(results): every row's partial 1, set for the whole chunk at once, no test for every row; the
            ////  loop over the rows is kept, as stock's own body is a loop over the outcomes)
            take_the_partials_of_the_chunk(row_o, s, n, 1.0);
      }
      //// (Stan's checks, in Stan's order: the outcomes, then beta finite)
      if (!every_row_checks) {
            stan::math::check_bounded(function, "categorical outcome out of support", ns, 1, beta.size());
      }
      stan::math::check_finite(function, "log odds parameter", beta);
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(sum_of_the_rows, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif

//// (agent 095, 25 Nov, A1 fix of #3's scan 21:4x: stock's categorical_logit_lpmf has no partials of its own; its
////  gradient is Stan's autodiff through log_softmax and sum. So each chunk runs those same Stan calls in stock's
////  order, and no partial is written here)
namespace nico {
namespace chunked_functions {

//// (cut CT2: O(K) histogram-count vari node for categorical_logit_lpmf: replaces O(R) row_o.nodes store & O(R) reverse
////  loop with O(K) category counts in log_softmax_o_.partials, skipping unobserved categories; does not skip on c09_seeded_pass)
class node_of_categorical_logit_counts final : public stan::math::vari {

public:
      const operand_run_by_chunks log_softmax_o_;
      const long K_;

      node_of_categorical_logit_counts(const double value,
                                       const operand_run_by_chunks& log_softmax_o,
                                       const long K)
          : stan::math::vari(value), log_softmax_o_(log_softmax_o), K_(K) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            for (long k = 0; k < K_; k++) {
                  const double cnt = log_softmax_o_.partials[k];
                  if (cnt > 0.0) {
                        log_softmax_o_.add_to_the_adjoint(k, seed * cnt);
                  }
            }

      }

};

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> categorical_logit_lpmf_by_chunks(const std::vector<int>& ns,
                                                             const T_prob& beta) {

      using stan::math::include_summand;
      using T_return = stan::return_type_t<T_prob>;
      static constexpr const char* function = "categorical_logit_lpmf";
      //// (stock prim/prob/categorical_logit_lpmf.hpp, in its order: the outcomes in [1, K] (data, read in place),
      ////  beta finite (K no more than min(50, chunk_size), the wiring's gate), include_summand, no outcomes)
      stan::math::check_bounded(function, "categorical outcome out of support", ns, 1, beta.size());
      const auto& beta_ref = stan::math::to_ref(beta);
      stan::math::check_finite(function, "log odds parameter", beta_ref);
      if constexpr (!include_summand<propto, T_prob>::value) {
            return 0.0;
      }
      if (ns.empty()) {
            return 0.0;
      }
      const long R = static_cast<long>(ns.size());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<std::vector<int>>()
          + bytes_of_a_row_of<Eigen::Matrix<T_return, -1, 1>>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (agent 095, 22:0x, Enzo's words via #2: "Stan's own calls under nested autodiff, with the inside_the_engine
      ////  guard held for the chunk". The N rows' sum runs chunk by chunk under nested autodiff, so its tape is freed
      ////  after every chunk; the adjoints Stan's own sum gives the K log_softmax vars are copied out of the nested
      ////  tape, added over the chunks, and are the partials of the one node. No partial is derived by hand)
      if constexpr (!stan::is_var<T_return>::value) {
            //// (stock's results vector of N, one chunk of it: one piece of the store of the evaluation, taken once before
            ////  the chunks and reused for every chunk)
            static_assert(sizeof(T_return) == sizeof(double), "a number fits in one number");
            T_return* const results_of_a_chunk
                = reinterpret_cast<T_return*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
            //// (stock's log_softmax_beta of K numbers: Stan's own body of log_softmax (prim/fun/log_softmax.hpp, beta -
            ////  log_sum_exp(beta)) written into a room of the store made once, never a K-vector of its own: a container
            ////  of a run-time size made during sampling goes in the workspace)
            const long K = static_cast<long>(beta.size());
            double* const log_softmax_beta = ::nico::auto_chunking::numbers_of_the_evaluation(K);
            const double log_sum_exp_beta = stan::math::log_sum_exp(beta_ref);
            for (long k = 0; k < K; k++) log_softmax_beta[k] = beta_ref.coeff(k) - log_sum_exp_beta;
            double lp_of_numbers = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  for (long k = 0; k < m; k++) results_of_a_chunk[k] = log_softmax_beta[ns[s + k] - 1];
                  lp_of_numbers += stan::math::sum(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(results_of_a_chunk, m));
            }
            return lp_of_numbers;
      } else {
            //// (cut CT2: O(K) histogram counts instead of O(R) row_o.nodes store & O(R) reverse loop; exact sequential
            ////  forward value sum matching stock sum(results); zero O(R) allocations)
            const long K = static_cast<long>(beta.size());
            const auto log_softmax_beta_of_ct2 = stan::math::to_ref(stan::math::log_softmax(beta_ref));
            operand_run_by_chunks lsm_o = operand_of(log_softmax_beta_of_ct2, K);
            fill_the_rows_of(lsm_o, log_softmax_beta_of_ct2, 0, K);
            for (long k = 0; k < K; k++) lsm_o.partials[k] = 0.0;
            double value_of_ct2 = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  for (long i = s; i < s + m; i++) {
                        const long idx = static_cast<long>(ns[i] - 1);
                        value_of_ct2 += lsm_o.value(idx);
                        lsm_o.partials[idx] += 1.0;
                  }
            }
            return stan::math::var(new node_of_categorical_logit_counts(value_of_ct2, lsm_o, K));
#if 0
            //// (cut CT1, cdb946f3, kept under #if 0)
            const auto log_softmax_beta_of_ct1 = stan::math::to_ref(stan::math::log_softmax(beta_ref));
            static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
            operand_run_by_chunks row_o;
            row_o.is_a_column = true;
            row_o.has_vars = true;
            row_o.kind_of_the_partial = 1;
            row_o.nodes = reinterpret_cast<stan::math::vari**>(::nico::auto_chunking::numbers_of_the_evaluation(R));
            double value_of_ct1 = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  for (long i = s; i < s + m; i++) {
                        const stan::math::var& result_i = log_softmax_beta_of_ct1.coeff(ns[i] - 1);
                        row_o.nodes[i] = result_i.vi_;
                        value_of_ct1 += result_i.val();
                  }
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value_of_ct1, &row_o, R, rows_of_a_chunk));
#endif
      }
      if constexpr (false) {
            //// (the nested-tape body CT1 replaces, kept, never built)
            const long K = static_cast<long>(beta.size());
            //// (stock: auto log_softmax_beta = to_ref(log_softmax(beta_ref)), once for the call: Stan's own log_softmax
            ////  of the column, its chunked route, the K results in the pool made once)
            const auto log_softmax_beta = stan::math::to_ref(stan::math::log_softmax(beta_ref));
            //// (operand 0: the K log_softmax vars, made by Stan's own log_softmax above; their partials in the store)
            operand_run_by_chunks o[1] = {operand_of(log_softmax_beta, K)};
            fill_the_rows_of(o[0], log_softmax_beta, 0, K);
            for (long k = 0; k < K; k++) o[0].partials[k] = 0.0;
            //// (the chunk's K inputs on the nested tape: one piece of the store, taken once, reused for every chunk)
            stan::math::var* const inputs_of_a_chunk
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(K));
            double value = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long k = 0; k < K; k++) new (&inputs_of_a_chunk[k]) stan::math::var(o[0].value(k));
                  //// (stock: results[i] = log_softmax_beta(ns[i] - 1))
                  for (long k = 0; k < m; k++) {
                        new (&results_of_a_chunk[k]) stan::math::var(inputs_of_a_chunk[ns[s + k] - 1]);
                  }
                  //// (stock: return sum(results); Stan's own sum of the chunk, its adjoints by Stan's own reverse; above
                  ////  min(48, chunk_size - 1) elements, rev/fun/sum.hpp's no-copy route inside a chunk, no arena copy)
                  namespace ac = ::nico::auto_chunking;
                  //// (the place of the store of the evaluation before the sum; the sum route's carves (its store of the m
                  ////  nodes, its operand record) are taken back to it once the chunk's grad() has read them, so the store
                  ////  holds one chunk's m at most, across a block's end too (operations_piece_00.hpp, #3))
                  const auto place = ac::place_of_the_store_of_the_evaluation();
                  //// (Stan's sum of the chunk's m results: Stan's sum on pieces of a fixed 48 elements when a chunk holds
                  ////  more than 48, its copy of each onto the arena of that fixed size, and each element left over added one
                  ////  at a go, the parts added; no map of the chunk's dynamic size m, as multi_gp_cholesky_lpdf.hpp's
                  ////  dot_self)
                  const bool pieces_of_48 = ac::chunk_size_of_the_model() - 1 >= 48;
                  stan::math::var sum_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var sum_of_the_results = 0.0;
                        long k = 0;
                        if (pieces_of_48) {
                              for (; k + 48 <= m; k += 48) {
                                    sum_of_the_results += stan::math::sum(Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(results_of_a_chunk + k));
                              }
                        }
                        for (; k < m; k++) sum_of_the_results += results_of_a_chunk[k];
                        return sum_of_the_results;
                  });
                  value += sum_of_the_chunk.val();
                  sum_of_the_chunk.grad();
                  for (long k = 0; k < K; k++) o[0].partials[k] += inputs_of_a_chunk[k].adj();
                  ac::back_to_the_place(place);
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, K, K));
      }
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
      //// (agent 095's 21:5x body, every chunk's calls on the main tape, kept, never compiled)
      T_return lp(0.0);
      bool first_chunk = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            //// (inside the chunk: every Stan call below runs Stan's own body on the chunk)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            //// (stock: results[i] = log_softmax_beta(ns[i] - 1))
            for (long k = 0; k < m; k++) {
                  new (&results_of_a_chunk[k]) T_return(log_softmax_beta(ns[s + k] - 1));
            }
            //// (stock: return sum(results); here Stan's own sum of each chunk, the chunks' sums added in order)
            const T_return sum_of_the_chunk
                = stan::math::sum(Eigen::Map<const Eigen::Matrix<T_return, -1, 1>>(results_of_a_chunk, m));
            if (first_chunk) {
                  lp = sum_of_the_chunk;
                  first_chunk = false;
            } else {
                  lp += sum_of_the_chunk;
            }
      }
      return lp;
#endif

}

}  // namespace chunked_functions
}  // namespace nico
