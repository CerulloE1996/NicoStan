#pragma once
//// categorical_lpmf of N outcomes, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562; the form of functions/categorical_logit_lpmf.hpp): Stan's own maths of
//// stan/math/prim/prob/categorical_lpmf.hpp (the std::vector<int> outcomes overload). The K-vector's own Stan
//// computation, log_theta = log(theta_ref), is done once for the call as Stan does it (K no more than
//// min(50, chunk_size), the wiring's gate); the N rows (row i: log_theta(ns[i] - 1)) run chunk by chunk into the store
//// of the evaluation made once instead of Stan's log_theta_ns vector of N vars and its sum. The one node's reverse adds
//// the adjoint times each row's partial (1, as Stan's sum) into that row's log_theta var, chunk by chunk; log's own
//// reverse then takes it to theta, as in Stan. Nothing bigger than min(50, chunk_size) is made for the N rows.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/categorical_lpmf_declared.hpp>

//// (agent 095, 25 Nov: the body of before the A1 fix, which wrote its own partials (stock has none), kept unused;
////  never defined, so never compiled. The body run now is below it)
#ifdef NICOSTAN_THE_HAND_PARTIALS_BODY_BEFORE_THE_A1_FIX_OF_25_NOV
namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> categorical_lpmf_by_chunks(const std::vector<int>& ns,
                                                       const T_prob& theta) {

      using stan::math::include_summand;
      static constexpr const char* function = "categorical_lpmf";
      const long R = static_cast<long>(ns.size());
      const long K = static_cast<long>(theta.size());
      //// (Stan: if (!include_summand<propto, T_prob>::value) return 0.0, after its checks)
      if constexpr (!include_summand<propto, T_prob>::value) {
            stan::math::check_bounded(function, "element of outcome array", ns, 1, theta.size());
            stan::math::check_simplex(function, "Probabilities parameter", stan::math::value_of(theta));
            return 0.0;
      }
      if (R == 0) {
            return 0.0;
      }
      //// (the K-vector's own Stan computation, once for the call, as Stan: log_theta = log(theta_ref))
      const auto log_theta = stan::math::log(theta);
      //// (a row reads its outcome in place, data, and its log_theta var's node and adjoint: the calculator's bytes of a
      ////  column of numbers and of a column of vars)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<std::vector<int>>()
          + bytes_of_a_row_of<Eigen::Matrix<stan::math::var, -1, 1>>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: row i's var, log_theta(ns[i] - 1), a column of vars whose nodes and partials sit in the store of
      ////  the evaluation, taken once, as operand_of takes a column of vars)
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
                  //// (Stan: log_theta_ns(i) = log_theta(ns[i] - 1); return sum(log_theta_ns))
                  const stan::math::var& log_theta_k = log_theta.coeff(k);
                  row_o.nodes[i] = log_theta_k.vi_;
                  sum_of_the_rows += log_theta_k.val();
            }
            //// (Stan's sum(log_theta_ns): every row's partial 1, set for the whole chunk at once)
            take_the_partials_of_the_chunk(row_o, s, n, 1.0);
      }
      //// (Stan's checks, in Stan's order: the outcomes, then theta a simplex)
      if (!every_row_checks) {
            stan::math::check_bounded(function, "element of outcome array", ns, 1, theta.size());
      }
      stan::math::check_simplex(function, "Probabilities parameter", stan::math::value_of(theta));
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(sum_of_the_rows, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif

//// (agent 095, 25 Nov, A1 fix of #3's scan 21:4x: stock's categorical_lpmf has no partials of its own; its gradient
////  is Stan's autodiff through log and sum. So each chunk runs those same Stan calls in stock's order, and no partial
////  is written here)
namespace nico {
namespace chunked_functions {

//// (cut CT1 b, cdb946f3: stock's log_theta_ns(i) = log_theta(ns[i] - 1), then rev/fun/sum.hpp :48-52,
////  x.adj().array() += vi.adj(): each outcome's log_theta element takes the adjoint once, i up. The one column's operand
////  (plain or held), the outcomes as ints in the store of the evaluation, and that line in chain(), chunk after chunk)
class node_of_the_outcomes_of_one_column final : public stan::math::vari {

public:
      const operand_run_by_chunks column_;
      const int* const outcomes_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_the_outcomes_of_one_column(const double value,
                                         const operand_run_by_chunks& column,
                                         const int* const outcomes,
                                         const long R,
                                         const long rows_of_a_chunk)
          : stan::math::vari(value), column_(column), outcomes_(outcomes), R_(R), rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (R_ <= 0) return;
            const double a = adj_;
            column_.add_to_the_adjoint(static_cast<long>(outcomes_[0] - 1), a);
            if (column_.plain_adds != nullptr) {
                  double* const pa = column_.plain_adds;
                  for (long i = 1; i < R_; i++) pa[outcomes_[i] - 1] += a;
            } else if (column_.of_operand == nullptr && column_.replayed_operation < 0 && !column_.reads_the_block) {
                  if (column_.vars != nullptr && column_.stride == 1) {
                        const stan::math::var* const vs = column_.vars;
                        for (long i = 1; i < R_; i++) vs[outcomes_[i] - 1].vi_->adj_ += a;
                  } else if (column_.vars == nullptr && column_.nodes != nullptr) {
                        stan::math::vari* const* const nsp = column_.nodes;
                        for (long i = 1; i < R_; i++) nsp[outcomes_[i] - 1]->adj_ += a;
                  } else {
                        for (long i = 1; i < R_; i++) column_.add_to_the_adjoint(static_cast<long>(outcomes_[i] - 1), a);
                  }
            } else {
                  for (long i = 1; i < R_; i++) column_.add_to_the_adjoint(static_cast<long>(outcomes_[i] - 1), a);
            }

      }

};

//// (cut CT2b: O(K) histogram-count vari node for categorical_lpmf: replaces O(R) outcomes store & O(R) reverse loop
////  with O(K) category counts in log_theta_o_.partials, skipping unobserved categories; does not skip on c09_seeded_pass)
class node_of_categorical_counts final : public stan::math::vari {

public:
      const operand_run_by_chunks log_theta_o_;
      const long K_;

      node_of_categorical_counts(const double value,
                                 const operand_run_by_chunks& log_theta_o,
                                 const long K)
          : stan::math::vari(value), log_theta_o_(log_theta_o), K_(K) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            for (long k = 0; k < K_; k++) {
                  const double cnt = log_theta_o_.partials[k];
                  if (cnt > 0.0) {
                        log_theta_o_.add_to_the_adjoint(k, seed * cnt);
                  }
            }

      }

};

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> categorical_lpmf_by_chunks(const std::vector<int>& ns,
                                                       const T_prob& theta) {

      using stan::math::include_summand;
      using T_return = stan::return_type_t<T_prob>;
      static constexpr const char* function = "categorical_lpmf";
      //// (stock prim/prob/categorical_lpmf.hpp, in its order: the outcomes in [1, K] (data, read in place), theta a
      ////  simplex (K no more than min(50, chunk_size), the wiring's gate), include_summand, no outcomes)
      stan::math::check_bounded(function, "element of outcome array", ns, 1, theta.size());
      const auto& theta_ref = stan::math::to_ref(theta);
      //// (cut CT5: fuse simplex check + log on observed categories only + partials into ONE pass over K using
      ////  theta_o.partials directly for category counts; eliminates log_theta, count_of_the_category, duplicate
      ////  operand_of, and unobserved-category logs. Original CT4 path preserved below)
      constexpr bool ct5_fused_counts = true;
      if constexpr (ct5_fused_counts && include_summand<propto, T_prob>::value && stan::is_var<T_return>::value) {
            if (ns.size() > 0) {
                  const long R = static_cast<long>(ns.size());
                  const long K = static_cast<long>(theta.size());
                  const long chunk_k = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T_prob>());
                  operand_run_by_chunks theta_o = operand_of(theta, K);
                  for (long s = 0; s < K; s += chunk_k) {
                        const long n = std::min(K - s, chunk_k);
                        for (long k = s; k < s + n; k++) theta_o.partials[k] = 0.0;
                  }
                  const int* const ns_ptr = ns.data();
                  for (long i = 0; i < R; i++) {
                        theta_o.partials[static_cast<long>(ns_ptr[i] - 1)] += 1.0;
                  }
                  double sum_theta = 0.0;
                  double value = 0.0;
                  bool every_category_checks = true;
                  for (long s = 0; s < K; s += chunk_k) {
                        const long n = std::min(K - s, chunk_k);
                        fill_the_rows_of(theta_o, theta, s, n);
                        for (long k = s; k < s + n; k++) {
                              const double th_k = theta_o.value(k);
                              every_category_checks = every_category_checks && (th_k >= 0.0);
                              sum_theta += th_k;
                              const double cnt = theta_o.partials[k];
                              if (cnt > 0.0) {
                                    if (th_k >= 0.0) {
                                          value += cnt * stan::math::log(th_k);
                                          theta_o.partials[k] = cnt / th_k;
                                    }
                              }
                        }
                  }
                  if (!every_category_checks || !(std::fabs(1.0 - sum_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
                        stan::math::check_simplex(function, "Probabilities parameter", stan::math::value_of(theta_ref));
                  }
                  return stan::math::var(new node_of_categorical_counts(value, theta_o, K));
            }
      }
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(theta.size()))) {
            //// (K of min(49, chunk_size) or more: Stan's check_simplex on theta's values chunk by chunk, as
            ////  dirichlet_lpdf.hpp 56-91; out of bounds, Stan's own check on the whole operand throws Stan's message)
            const long K = static_cast<long>(theta.size());
            const long rows_of_a_chunk_of_the_categories = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T_prob>());
            //// (kind 1: read for its values only, so no partials of its own in the store)
            operand_run_by_chunks theta_o = operand_of(theta, K, 1);
            double sum_theta = 0.0;
            bool every_category_checks = true;
            for (long s = 0; s < K; s += rows_of_a_chunk_of_the_categories) {
                  const long n = std::min(K - s, rows_of_a_chunk_of_the_categories);
                  fill_the_rows_of(theta_o, theta, s, n);
                  const auto theta_dbl = values_of_the_chunk(theta_o, theta, s, n);
                  every_category_checks = every_category_checks && every_one_of(theta_dbl >= 0.0);
                  sum_theta += sum_of_the_chunk(theta_dbl, n);
            }
            if (!every_category_checks || !(std::fabs(1.0 - sum_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
                  stan::math::check_simplex(function, "Probabilities parameter", stan::math::value_of(theta_ref));
            }
      } else {
            stan::math::check_simplex(function, "Probabilities parameter", stan::math::value_of(theta_ref));
      }
      if constexpr (!include_summand<propto, T_prob>::value) {
            return 0.0;
      }
      if (ns.size() == 0) {
            return 0.0;
      }
      //// (cut CT3: stock's log_theta = log(theta_ref) is a vector of K, and the wiring sends every K here
      ////  (prim/prob/categorical_lpmf.hpp :75-77 test no K), so no whole vector is made: the K logs are numbers in the
      ////  store of the evaluation, taken once, filled chunk by chunk of the categories by Stan's own log on theta's
      ////  values. The rows' calculator is called first, so the categories' call is the one open for NT1 at the nested
      ////  loop below. Before, kept:)
      //// (stock: log_theta = log(theta_ref), once for the call, K small: no more than min(50, chunk_size) elements,
      ////  the wiring's gate)
      // const auto log_theta = stan::math::to_ref(stan::math::log(theta_ref));
      const long R = static_cast<long>(ns.size());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<std::vector<int>>()
          + bytes_of_a_row_of<Eigen::Matrix<T_return, -1, 1>>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      const long K = static_cast<long>(theta.size());
      const long rows_of_a_chunk_of_the_categories = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T_prob>());
      operand_run_by_chunks theta_o = operand_of(theta, K);
      double* const log_theta = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      for (long s = 0; s < K; s += rows_of_a_chunk_of_the_categories) {
            const long n = std::min(K - s, rows_of_a_chunk_of_the_categories);
            fill_the_rows_of(theta_o, theta, s, n);
            for (long k = s; k < s + n; k++) log_theta[k] = stan::math::log(theta_o.value(k));
      }
      if constexpr (!stan::is_var<T_return>::value) {
            //// (stock's log_theta_ns vector of N, one chunk of it: one piece of the store of the evaluation, taken once
            ////  before the chunks and reused for every chunk)
            static_assert(sizeof(T_return) == sizeof(double), "a number fits in one number");
            T_return* const log_theta_ns_of_a_chunk
                = reinterpret_cast<T_return*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
            double lp_of_numbers = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  //// (cut CT3: the K logs are numbers. Before, kept:)
                  // for (long k = 0; k < m; k++) log_theta_ns_of_a_chunk[k] = log_theta(ns[s + k] - 1);
                  for (long k = 0; k < m; k++) log_theta_ns_of_a_chunk[k] = log_theta[ns[s + k] - 1];
                  lp_of_numbers
                      += stan::math::sum(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(log_theta_ns_of_a_chunk, m));
            }
            return lp_of_numbers;
      } else {
            //// (cut CT3: each category's count of outcomes, numbers in the store of the evaluation, and the value in
            ////  stock's row order from the K logs)
            double* const count_of_the_category = ::nico::auto_chunking::numbers_of_the_evaluation(K);
            for (long k = 0; k < K; k++) count_of_the_category[k] = 0.0;
            double value = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  for (long i = s; i < s + m; i++) {
                        const long idx = static_cast<long>(ns[i] - 1);
                        value += log_theta[idx];
                        count_of_the_category[idx] += 1.0;
                  }
            }
            //// (cut CT4: Stan's rev/core/operator_multiplication.hpp + rev/fun/log.hpp:20 chain() callbacks on doubles,
            ////  zero nested_rev_autodiff and zero room_of_the_chunk; original nested_rev_autodiff block preserved in else)
            constexpr bool ct4_number_callbacks = true;
            if constexpr (ct4_number_callbacks) {
                  const bool refill_theta = (K > rows_of_a_chunk_of_the_categories);
                  for (long s = 0; s < K; s += rows_of_a_chunk_of_the_categories) {
                        const long n = std::min(K - s, rows_of_a_chunk_of_the_categories);
                        if (refill_theta) fill_the_rows_of(theta_o, theta, s, n);
                        for (long k = 0; k < n; k++) {
                              const double cnt = count_of_the_category[s + k];
                              theta_o.take_the_partial(s + k, (cnt > 0.0) ? (cnt / theta_o.value(s + k)) : 0.0);
                        }
                  }
            } else {
                  //// (chunk by chunk of the categories: Stan's own log on the chunk's fresh copies of theta under nested
                  ////  autodiff, each times its count, so the adjoint Stan's own reverse gives each copy is theta's partial; a
                  ////  category with no outcome takes no log, so its partial is 0)
                  static_assert(sizeof(stan::math::var) == sizeof(double), "one node's pointer");
                  double* const room_of_the_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk_of_the_categories);
                  stan::math::var* const theta_vars_of_a_chunk = reinterpret_cast<stan::math::var*>(room_of_the_chunk);
                  for (long s = 0; s < K; s += rows_of_a_chunk_of_the_categories) {
                        const long n = std::min(K - s, rows_of_a_chunk_of_the_categories);
                        fill_the_rows_of(theta_o, theta, s, n);
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        for (long k = 0; k < n; k++) new (theta_vars_of_a_chunk + k) stan::math::var(theta_o.value(s + k));
                        stan::math::var lp_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              stan::math::var lp_v = 0.0;
                              for (long k = 0; k < n; k++) {
                                    if (count_of_the_category[s + k] > 0.0) {
                                          lp_v += count_of_the_category[s + k] * stan::math::log(theta_vars_of_a_chunk[k]);
                                    }
                              }
                              return lp_v;
                        });
                        lp_of_the_chunk.grad();
                        for (long k = 0; k < n; k++) theta_o.take_the_partial(s + k, theta_vars_of_a_chunk[k].adj());
                  }
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, &theta_o, K, rows_of_a_chunk_of_the_categories));
#if 0
            //// (cut CT2b: O(K) histogram counts in existing log_theta_of_ct1.partials instead of O(R) outcomes store
            ////  and O(R) reverse loop; exact sequential forward value sum; zero O(R) allocations)
            const long K = static_cast<long>(theta.size());
            const long rows_of_a_chunk_of_the_categories
                = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<Eigen::Matrix<T_return, -1, 1>>());
            operand_run_by_chunks log_theta_of_ct1 = operand_of(log_theta, K);
            for (long s = 0; s < K; s += rows_of_a_chunk_of_the_categories) {
                  const long n = std::min(K - s, rows_of_a_chunk_of_the_categories);
                  fill_the_rows_of(log_theta_of_ct1, log_theta, s, n);
            }
            for (long k = 0; k < K; k++) log_theta_of_ct1.partials[k] = 0.0;
            double value_of_ct2 = 0.0;
            if (R > 0) {
                  const long idx0 = static_cast<long>(ns[0] - 1);
                  value_of_ct2 += log_theta_of_ct1.value(idx0);
                  log_theta_of_ct1.partials[idx0] += 1.0;
                  if (log_theta_of_ct1.plain_values != nullptr) {
                        const double* const pv = log_theta_of_ct1.plain_values;
                        for (long i = 1; i < R; i++) {
                              const long idx = static_cast<long>(ns[i] - 1);
                              value_of_ct2 += pv[idx];
                              log_theta_of_ct1.partials[idx] += 1.0;
                        }
                  } else if (log_theta_of_ct1.of_operand == nullptr && log_theta_of_ct1.replayed_operation < 0
                             && !log_theta_of_ct1.reads_the_block && log_theta_of_ct1.vars == nullptr
                             && log_theta_of_ct1.nodes != nullptr) {
                        stan::math::vari* const* const nsp = log_theta_of_ct1.nodes;
                        for (long i = 1; i < R; i++) {
                              const long idx = static_cast<long>(ns[i] - 1);
                              value_of_ct2 += nsp[idx]->val_;
                              log_theta_of_ct1.partials[idx] += 1.0;
                        }
                  } else {
                        for (long i = 1; i < R; i++) {
                              const long idx = static_cast<long>(ns[i] - 1);
                              value_of_ct2 += log_theta_of_ct1.value(idx);
                              log_theta_of_ct1.partials[idx] += 1.0;
                        }
                  }
            }
            return stan::math::var(new node_of_categorical_counts(value_of_ct2, log_theta_of_ct1, K));
#endif  //// (end of CT2b, before cut CT3)
#if 0
            //// (cut CT1 b, kept under #if 0)
            int* const outcomes = reinterpret_cast<int*>(::nico::auto_chunking::numbers_of_the_evaluation((R + 1) / 2));
            double value_of_ct1 = 0.0;
            if (R > 0) {
                  outcomes[0] = ns[0];
                  value_of_ct1 += log_theta_of_ct1.value(static_cast<long>(ns[0] - 1));
                  if (log_theta_of_ct1.plain_values != nullptr) {
                        const double* const pv = log_theta_of_ct1.plain_values;
                        for (long i = 1; i < R; i++) {
                              const int ni = ns[i];
                              outcomes[i] = ni;
                              value_of_ct1 += pv[ni - 1];
                        }
                  } else if (log_theta_of_ct1.of_operand == nullptr && log_theta_of_ct1.replayed_operation < 0
                             && !log_theta_of_ct1.reads_the_block && log_theta_of_ct1.vars == nullptr
                             && log_theta_of_ct1.nodes != nullptr) {
                        stan::math::vari* const* const nsp = log_theta_of_ct1.nodes;
                        for (long i = 1; i < R; i++) {
                              const int ni = ns[i];
                              outcomes[i] = ni;
                              value_of_ct1 += nsp[ni - 1]->val_;
                        }
                  } else {
                        for (long i = 1; i < R; i++) {
                              const int ni = ns[i];
                              outcomes[i] = ni;
                              value_of_ct1 += log_theta_of_ct1.value(static_cast<long>(ni - 1));
                        }
                  }
            }
            return stan::math::var(new node_of_the_outcomes_of_one_column(value_of_ct1, log_theta_of_ct1, outcomes, R,
                                                                          rows_of_a_chunk));
#endif
      }
#if 0
      //// (the two nested-tape arms CT1 b replaces, kept, never built)
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(theta.size()))) {
            //// (K of min(49, chunk_size) or more. log_theta above is Stan's own log of theta, its chunked route, held
            ////  over the store; any of its K rows is read through operand_of (a held column's replay_at_rows). The N
            ////  rows, log_theta(ns[i] - 1), and Stan's own sum of them run chunk by chunk under nested autodiff, as the
            ////  small-K body below; each row's adjoint from Stan's own sum is added into log_theta's row ns[i] - 1, as
            ////  stock's log_theta_ns(i) is log_theta(ns[i] - 1) itself; log's own reverse takes it to theta, as in
            ////  Stan. Nothing of K or N elements is made outside the store of the evaluation)
            const long K = static_cast<long>(theta.size());
            const long rows_of_a_chunk_of_the_categories
                = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<Eigen::Matrix<T_return, -1, 1>>());
            //// (the one operand: the K log_theta vars; their partials in the store, zeroed chunk by chunk)
            operand_run_by_chunks log_theta_o = operand_of(log_theta, K);
            for (long s = 0; s < K; s += rows_of_a_chunk_of_the_categories) {
                  const long n = std::min(K - s, rows_of_a_chunk_of_the_categories);
                  fill_the_rows_of(log_theta_o, log_theta, s, n);
                  for (long k = s; k < s + n; k++) log_theta_o.partials[k] = 0.0;
            }
            double value = 0.0;
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  //// (stock: log_theta_ns(i) = log_theta(ns[i] - 1), the chunk's m rows)
                  for (long k = 0; k < m; k++) {
                        new (&log_theta_ns_of_a_chunk[k]) stan::math::var(log_theta_o.value(ns[s + k] - 1));
                  }
                  //// (stock: return sum(log_theta_ns); Stan's own sum of the chunk, its adjoints by Stan's own reverse)
                  //// (Stan's sum of the chunk's m terms: on pieces of a fixed 48 when a chunk holds more than 48, each
                  ////  piece's arena copy of that fixed size, and each term left over added one at a go)
                  const bool pieces_of_48 = ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48;
                  stan::math::var sum_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var sum_of_the_terms = 0.0;
                        long k = 0;
                        if (pieces_of_48) {
                              for (; k + 48 <= m; k += 48) {
                                    sum_of_the_terms += stan::math::sum(Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(log_theta_ns_of_a_chunk + k));
                              }
                        }
                        for (; k < m; k++) sum_of_the_terms += log_theta_ns_of_a_chunk[k];
                        return sum_of_the_terms;
                  });
                  value += sum_of_the_chunk.val();
                  sum_of_the_chunk.grad();
                  for (long k = 0; k < m; k++) log_theta_o.partials[ns[s + k] - 1] += log_theta_ns_of_a_chunk[k].adj();
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, &log_theta_o, K,
                                                                           rows_of_a_chunk_of_the_categories));
      } else {
            const long K = static_cast<long>(theta.size());
            //// (operand 0: the K log_theta vars, made by Stan's own log above; their partials in the store)
            operand_run_by_chunks o[1] = {operand_of(log_theta, K)};
            fill_the_rows_of(o[0], log_theta, 0, K);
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
                  //// (stock: log_theta_ns(i) = log_theta(ns[i] - 1))
                  for (long k = 0; k < m; k++) {
                        new (&log_theta_ns_of_a_chunk[k]) stan::math::var(inputs_of_a_chunk[ns[s + k] - 1]);
                  }
                  //// (stock: return sum(log_theta_ns); Stan's own sum of the chunk, its adjoints by Stan's own reverse)
                  //// (Stan's sum of the chunk's m terms: on pieces of a fixed 48 when a chunk holds more than 48, each
                  ////  piece's arena copy of that fixed size, and each term left over added one at a go)
                  const bool pieces_of_48 = ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48;
                  stan::math::var sum_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var sum_of_the_terms = 0.0;
                        long k = 0;
                        if (pieces_of_48) {
                              for (; k + 48 <= m; k += 48) {
                                    sum_of_the_terms += stan::math::sum(Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(log_theta_ns_of_a_chunk + k));
                              }
                        }
                        for (; k < m; k++) sum_of_the_terms += log_theta_ns_of_a_chunk[k];
                        return sum_of_the_terms;
                  });
                  value += sum_of_the_chunk.val();
                  sum_of_the_chunk.grad();
                  for (long k = 0; k < K; k++) o[0].partials[k] += inputs_of_a_chunk[k].adj();
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, K, K));
      }
#endif  //// (end of the arms CT1 b replaces)
#ifdef NICOSTAN_THE_MAIN_TAPE_BODY_OF_AGENT_095_BEFORE_NESTED_AUTODIFF_22_0X
      //// (agent 095's 21:5x body, every chunk's calls on the main tape, kept, never compiled)
      T_return lp(0.0);
      bool first_chunk = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            //// (inside the chunk: every Stan call below runs Stan's own body on the chunk)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            //// (stock: log_theta_ns(i) = log_theta(ns[i] - 1))
            for (long k = 0; k < m; k++) {
                  new (&log_theta_ns_of_a_chunk[k]) T_return(log_theta(ns[s + k] - 1));
            }
            //// (stock: return sum(log_theta_ns); here Stan's own sum of each chunk, the chunks' sums added in order)
            const T_return sum_of_the_chunk
                = stan::math::sum(Eigen::Map<const Eigen::Matrix<T_return, -1, 1>>(log_theta_ns_of_a_chunk, m));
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
