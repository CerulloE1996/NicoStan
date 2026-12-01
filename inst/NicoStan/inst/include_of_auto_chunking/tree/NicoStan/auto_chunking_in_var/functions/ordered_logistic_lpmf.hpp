#pragma once
//// ordered_logistic_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/ordered_logistic_lpmf.hpp, term for term (per row the cut above
//// and below its category, cut1 = lambda - cuts_y1, cut2 = lambda - cuts_y2; -log1p_exp(cut1), -log1p_exp(-cut2) and
//// log1m_exp(cut1 - cut2) as Stan writes them; the partials d1 and d2, lambda's d1 - d2, the cut above taking d2 and
//// the cut below minus d1), written into the store of the evaluation made once instead of the N-long arrays Stan
//// makes. Its rows are the N locations; the cutpoints are one vector of K - 1 (every row reads it, its partials added
//// across the chunks) or an array of N of them (row i reads its own), held as an operand of the helper of
//// C_l (K - 1) rows. The categories y are read in place as data. The forward runs the value and each row's partials
//// chunk by chunk (the calculator's chunk length); the reverse adds the adjoint times the partials chunk by chunk. A
//// column of locations and a vector of cutpoints of vars, two lengths, are the helper's two nodes, their values added
//// (as poisson_log_glm_lpmf does); otherwise one node. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (a value of two operands of different lengths that run by chunks, each a column of rows_a or rows_b: the helper's
////  node over each length, their values added, when both are columns of vars; else one node over the column's length)
inline stan::math::var one_value_of_two_lengths(const double value,
                                                const operand_run_by_chunks& a,
                                                const long rows_a,
                                                const operand_run_by_chunks& b,
                                                const long rows_b) {

      const bool a_is_a_column_of_vars = a.has_vars && a.is_a_column;
      const bool b_is_a_column_of_vars = b.has_vars && b.is_a_column;
      if (a_is_a_column_of_vars && b_is_a_column_of_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(
                       value, &a, rows_a, ::nico::auto_chunking::chunk_size_of(rows_a)))
                   + stan::math::var(new node_of_a_function_run_by_chunks<1>(
                       0.0, &b, rows_b, ::nico::auto_chunking::chunk_size_of(rows_b)));
      }
      const operand_run_by_chunks two[2] = {a, b};
      if (a_is_a_column_of_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(
                value, two, rows_a, ::nico::auto_chunking::chunk_size_of(rows_a)));
      }
      if (b_is_a_column_of_vars) {
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(
                value, two, rows_b, ::nico::auto_chunking::chunk_size_of(rows_b)));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(value, two, 0, 1));

}
//// (every vector of an array of cutpoint vectors is a plain buffer of vars or of numbers: no read of the nuisance
////  block, no vector waiting, no vector the engine holds for an operation)
template <typename T_cut>
inline bool every_vector_is_a_plain_buffer(const T_cut& c) {

      using D = std::decay_t<T_cut>;
      if constexpr (stan::is_std_vector<D>::value) {
            using E = std::decay_t<typename D::value_type>;
            if constexpr (std::is_same<E, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  namespace ac = ::nico::auto_chunking;
                  for (const E& v : c) {
                        const auto& s = ac::storage_of(const_cast<E&>(v));
                        if (s.nico_is_a_nuisance() || s.nico_waits() || s.nico_holds_an_operation()) return false;
                  }
            }
            return true;
      } else {
            return rows_are_read_by_chunks(c);
      }

}
//// (the operand of the cutpoints, C_l (K - 1) rows: one vector through the helper; an array of vectors of vars with
////  its nodes laid row after row in the store of the evaluation, filled once; an array of numbers read in place)
template <typename T_cut>
inline operand_run_by_chunks operand_of_the_cutpoints(const T_cut& c,
                                                      const long C_l,
                                                      const long K) {

      using D = std::decay_t<T_cut>;
      constexpr bool has_vars = !stan::is_constant_all<T_cut>::value;
      operand_run_by_chunks o;
      if constexpr (has_vars) {
            const long rows = C_l * (K - 1);
            if constexpr (stan::is_std_vector<D>::value) {
                  o = operand_of(c, rows);
                  for (long j = 0; j < C_l; j++) {
                        for (long k = 0; k < K - 1; k++) o.nodes[j * (K - 1) + k] = c[j].coeff(k).vi_;
                  }
            } else {
                  o = operand_of(c, rows);
                  fill_the_rows_of(o, c, 0, rows);
            }
            for (long r = 0; r < rows; r++) o.partials[r] = 0.0;
      }
      return o;

}
//// (cut OL3: streaming vari node for ordered_logistic_lpmf over a pure-numbers held lambda DAG, Task 20b:
////  holds only 10 scalar/pointer fields on Stan's arena, reuses O(chunk_size) chain scratch 2811281626L,
////  zero O(N) replay_values / replay_adjoints / partials stores)
class node_of_streamed_ordered_logistic_lpmf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long N_;
      const long rows_of_a_chunk_;
      const int* const y_ptr_;
      const int y_scalar_;
      const long K_;
      const double* const cut_vals_;
      const operand_run_by_chunks* const cut_o_;

      node_of_streamed_ordered_logistic_lpmf(const double value,
                                             const long lambda_place,
                                             const long N,
                                             const long rows_of_a_chunk,
                                             const int* const y_ptr,
                                             const int y_scalar,
                                             const long K,
                                             const double* const cut_vals,
                                             const operand_run_by_chunks* const cut_o)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            K_(K),
            cut_vals_(cut_vals),
            cut_o_(cut_o) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            if (adj_ == 0.0) return;
            if (cut_o_ != nullptr && cut_o_->reads_the_block
                && __builtin_expect(ac::off_tls_aux().c09_probe_pass_of_the_evaluation == th.evaluations, 0)) {
                  ac::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            if (cut_o_ != nullptr) {
                  for (long k = 0; k < K_ - 1; k++) cut_o_->partials[k] = 0.0;
            }
            const long chunk_cap = std::min(N_, rows_of_a_chunk_);
            double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281626L>>(9 * chunk_cap).data();
            double* const cuts_y1_buf = work;
            double* const cuts_y2_buf = work + chunk_cap;
            double* const cut1_buf = work + 2 * chunk_cap;
            double* const cut2_buf = work + 3 * chunk_cap;
            double* const exp_m_cut1_buf = work + 4 * chunk_cap;
            double* const exp_m_cut2_buf = work + 5 * chunk_cap;
            double* const exp_cuts_diff_buf = work + 6 * chunk_cap;
            double* const d1_buf = work + 7 * chunk_cap;
            double* const d2_buf = work + 8 * chunk_cap;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(lambda_place_,
                                             N_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const long y_i = y_ptr_ != nullptr ? static_cast<long>(y_ptr_[b + k]) : static_cast<long>(y_scalar_);
                                                         cuts_y1_buf[k] = y_i != K_ ? cut_vals_[y_i - 1] : INFINITY;
                                                         cuts_y2_buf[k] = y_i != 1 ? cut_vals_[y_i - 2] : -INFINITY;
                                                   }
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> lam(vals, m);
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> cuts_y1(cuts_y1_buf, m);
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> cuts_y2(cuts_y2_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> cut2(cut2_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> cut1(cut1_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_cut1(exp_m_cut1_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_cut2(exp_m_cut2_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_cuts_diff(exp_cuts_diff_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> d1(d1_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> d2(d2_buf, m);
                                                   cut2 = lam - cuts_y2;
                                                   cut1 = lam - cuts_y1;
                                                   exp_m_cut1 = (-cut1).exp();
                                                   exp_m_cut2 = (-cut2).exp();
                                                   exp_cuts_diff = (cuts_y2 - cuts_y1).exp();
                                                   d1 = (cut2 > 0.0).select(exp_m_cut2 / (1.0 + exp_m_cut2), 1.0 / (1.0 + cut2.exp())) - exp_cuts_diff / (exp_cuts_diff - 1.0);
                                                   d2 = 1.0 / (1.0 - exp_cuts_diff) - (cut1 > 0.0).select(exp_m_cut1 / (1.0 + exp_m_cut1), 1.0 / (1.0 + cut1.exp()));
                                                   Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (d1 - d2);
                                                   if (cut_o_ != nullptr) {
                                                         for (long k = 0; k < m; k++) {
                                                               const long y_i = y_ptr_ != nullptr ? static_cast<long>(y_ptr_[b + k]) : static_cast<long>(y_scalar_);
                                                               if (y_i != K_) cut_o_->partials[y_i - 1] += d2_buf[k];
                                                               if (y_i != 1) cut_o_->partials[y_i - 2] -= d1_buf[k];
                                                         }
                                                   }
                                             });
            if (cut_o_ != nullptr) {
                  for (long k = 0; k < K_ - 1; k++) {
                        cut_o_->add_to_the_adjoint(k, seed * cut_o_->partials[k]);
                  }
            }

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_cut>
stan::return_type_t<T_loc, T_cut> ordered_logistic_lpmf_by_chunks(const T_y& y,
                                                                  const T_loc& lambda,
                                                                  const T_cut& c) {

      using stan::math::include_summand;
      static constexpr const char* function = "ordered_logistic";
      stan::vector_seq_view<T_cut> c_vec(c);
      const long N = static_cast<long>(stan::math::size(lambda));
      const long C_l = static_cast<long>(stan::math::size_mvt(c));
      stan::math::check_consistent_sizes(function, "Integers", y, "Locations", lambda);
      if (C_l > 1) {
            stan::math::check_size_match(function, "Length of location variables ", N, "Number of cutpoint vectors ",
                                         C_l);
      }
      stan::scalar_seq_view<T_y> y_seq(y);
      //// (cut MW2-3: size the chunk loop via the calculator so bytes_of_one_chunk governs it uniformly)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row_of<T_loc>() + 8L);
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool cut_has_vars = !stan::is_constant_all<T_cut>::value;
      //// (cut OL3: stream pure-numbers held lambda DAG chunk-by-chunk with O(chunk_size) scratch and zero O(N)
      ////  replay_values / replay_adjoints / partials stores whenever C_l == 1 and y outlives forward until chain())
      if constexpr (lambda_has_vars) {
            namespace ac = ::nico::auto_chunking;
            const bool y_persists = [&]() -> bool {
                  if constexpr (std::is_integral<std::decay_t<T_y>>::value) {
                        return true;
                  } else if constexpr (std::is_same<std::decay_t<T_y>, std::vector<int>>::value) {
                        return static_cast<long>(y.size()) == N && !ac::is_on_the_stack(&y);
                  } else {
                        return false;
                  }
            }();
            long lambda_place = -1;
            if (N > 0 && C_l == 1 && y_persists && can_stream_pure_numbers_held_operand(lambda, N, lambda_place)) {
                  const long K = static_cast<long>(c_vec[0].size()) + 1;
                  operand_run_by_chunks cut_o = operand_of_the_cutpoints(c, 1, K);
                  double* const cut_vals = K > 1 ? ac::numbers_of_the_evaluation(K - 1) : nullptr;
                  for (long k = 0; k < K - 1; k++) {
                        if constexpr (cut_has_vars) {
                              cut_vals[k] = cut_o.value(k);
                        } else {
                              cut_vals[k] = static_cast<double>(c_vec[0].coeff(k));
                        }
                  }
                  bool c_ok = true;
                  for (long k = 1; k < K - 1; k++) c_ok = c_ok && cut_vals[k] > cut_vals[k - 1];
                  if (K > 1) {
                        if (K > 2) c_ok = c_ok && std::isfinite(cut_vals[K - 2]);
                        c_ok = c_ok && std::isfinite(cut_vals[0]);
                  }
                  const int* y_ptr = nullptr;
                  int y_scalar = 0;
                  if constexpr (std::is_integral<std::decay_t<T_y>>::value) {
                        y_scalar = static_cast<int>(y);
                  } else {
                        y_ptr = y_seq.data();
                  }
                  const long chunk_cap = std::min(N, rows_of_a_chunk);
                  double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281626L>>(9 * chunk_cap).data();
                  double* const cuts_y1_buf = work;
                  double* const cuts_y2_buf = work + chunk_cap;
                  double* const cut1_buf = work + 2 * chunk_cap;
                  double* const cut2_buf = work + 3 * chunk_cap;
                  bool lambda_ok = true;
                  double first_bad_lambda = 0.0;
                  bool y_ok = true;
                  double logp = 0.0;
                  stream_pure_numbers_held_forward(lambda_place,
                                                   N,
                                                   rows_of_a_chunk,
                                                   [&](const long b, const long m, const double* const vals) {
                                                         for (long k = 0; k < m; k++) {
                                                               if (!std::isfinite(vals[k])) {
                                                                     if (lambda_ok) first_bad_lambda = vals[k];
                                                                     lambda_ok = false;
                                                               }
                                                         }
                                                         if (!lambda_ok) return;
                                                         if constexpr (std::is_integral<std::decay_t<T_y>>::value) {
                                                               if (y_scalar < 1 || y_scalar > K) y_ok = false;
                                                         } else {
                                                               for (long k = 0; k < m; k++) {
                                                                     const int y_i = y_ptr[b + k];
                                                                     if (y_i < 1 || y_i > K) y_ok = false;
                                                               }
                                                         }
                                                         if (!y_ok || !c_ok) return;
                                                         if constexpr (!include_summand<propto, T_loc, T_cut>::value) return;
                                                         for (long k = 0; k < m; k++) {
                                                               const long y_i = y_ptr != nullptr ? static_cast<long>(y_ptr[b + k]) : static_cast<long>(y_scalar);
                                                               cuts_y1_buf[k] = y_i != K ? cut_vals[y_i - 1] : INFINITY;
                                                               cuts_y2_buf[k] = y_i != 1 ? cut_vals[y_i - 2] : -INFINITY;
                                                         }
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> lam(vals, m);
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> cuts_y1(cuts_y1_buf, m);
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> cuts_y2(cuts_y2_buf, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>> cut2(cut2_buf, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>> cut1(cut1_buf, m);
                                                         cut2 = lam - cuts_y2;
                                                         cut1 = lam - cuts_y1;
                                                         const auto m_log_1p_exp_cut1 = (cut1 > 0.0).select(-cut1, 0.0) - (-cut1.abs()).exp().log1p();
                                                         const auto m_log_1p_exp_m_cut2 = (cut2 <= 0.0).select(cut2, 0.0) - (-cut2.abs()).exp().log1p();
                                                         if constexpr (stan::is_vector<T_y>::value) {
                                                               const Eigen::Map<const Eigen::Array<stan::value_type_t<T_y>, -1, 1>> y_chunk(y_ptr + b, m);
                                                               const auto log1m_exp_cuts_diff
                                                                   = (cut1 - cut2).unaryExpr([](const double v) { return stan::math::log1m_exp(v); });
                                                               logp += (y_chunk == 1)
                                                                           .select(m_log_1p_exp_cut1,
                                                                                   (y_chunk == static_cast<stan::value_type_t<T_y>>(K))
                                                                                       .select(m_log_1p_exp_m_cut2,
                                                                                               m_log_1p_exp_m_cut2 + log1m_exp_cuts_diff + m_log_1p_exp_cut1))
                                                                           .sum();
                                                         } else {
                                                               if (y_scalar == 1) {
                                                                     logp += m_log_1p_exp_cut1.sum();
                                                               } else if (y_scalar == K) {
                                                                     logp += m_log_1p_exp_m_cut2.sum();
                                                               } else {
                                                                     const auto log1m_exp_cuts_diff
                                                                         = (cut1 - cut2).unaryExpr([](const double v) { return stan::math::log1m_exp(v); });
                                                                     logp += (m_log_1p_exp_m_cut2 + log1m_exp_cuts_diff + m_log_1p_exp_cut1).sum();
                                                               }
                                                         }
                                                   });
                  if (!lambda_ok) {
                        stan::math::check_finite(function, "Location parameter", first_bad_lambda);
                  }
                  if (!y_ok) {
                        stan::math::check_bounded(function, "Random variable", y, 1, K);
                  }
                  if (!c_ok) {
                        stan::math::check_ordered(function, "Cut-points", stan::math::value_of(c_vec[0]));
                        if (K > 1) {
                              if (K > 2) stan::math::check_finite(function, "Final cut-point", cut_vals[K - 2]);
                              stan::math::check_finite(function, "First cut-point", cut_vals[0]);
                        }
                  }
                  if constexpr (!include_summand<propto, T_loc, T_cut>::value) {
                        return stan::math::var(0.0);
                  }
                  const operand_run_by_chunks* const cut_rec
                      = cut_has_vars ? &a_record_in_the_store_of_the_evaluation(cut_o) : nullptr;
                  return stan::math::var(new node_of_streamed_ordered_logistic_lpmf(logp,
                                                                                    lambda_place,
                                                                                    N,
                                                                                    rows_of_a_chunk,
                                                                                    y_ptr,
                                                                                    y_scalar,
                                                                                    K,
                                                                                    cut_vals,
                                                                                    cut_rec));
            }
      }
      //// (operand 0: lambda, N rows)
      operand_run_by_chunks lambda_o = operand_of(lambda, N);
      //// (the first pass: lambda's rows filled and Stan's check of them, finite)
      bool every_row_checks = true;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long n = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, n);
            for (long i = s; i < s + n; i++) every_row_checks = every_row_checks && std::isfinite(lambda_o.value(i));
      }
      if (!every_row_checks) {
            stans_check_on_the_rows(function, "Location parameter", lambda_o, N, stans_check_of_a_row::finite);
      }
      if (C_l == 0 || N == 0) {
            return stan::math::var(0.0);
      }
      const long K = static_cast<long>(c_vec[0].size()) + 1;
      stan::math::check_bounded(function, "Random variable", y, 1, K);
      //// (operand 1: the cutpoints, C_l (K - 1) rows)
      for (long j = 0; j < C_l; j++) {
            stan::math::check_size_match(function, "One cutpoint set", c_vec[j].size(), "First cutpoint set", K - 1);
      }
      operand_run_by_chunks cut_o = operand_of_the_cutpoints(c, C_l, K);
      auto cut_of = [&](const long j, const long k) -> double {
            if constexpr (cut_has_vars) {
                  return cut_o.value(j * (K - 1) + k);
            } else {
                  return static_cast<double>(c_vec[j].coeff(k));
            }
      };
      //// (Stan's checks of each cutpoint set: ordered, the last and the first finite; its own check throws its message)
      for (long j = 0; j < C_l; j++) {
            bool this_set_checks = true;
            for (long k = 1; k < K - 1; k++) this_set_checks = this_set_checks && cut_of(j, k) > cut_of(j, k - 1);
            if (K > 1) {
                  if (K > 2) this_set_checks = this_set_checks && std::isfinite(cut_of(j, K - 2));
                  this_set_checks = this_set_checks && std::isfinite(cut_of(j, 0));
            }
            if (!this_set_checks) {
                  stan::math::check_ordered(function, "Cut-points", stan::math::value_of(c_vec[j]));
                  if (K > 1) {
                        if (K > 2) stan::math::check_finite(function, "Final cut-point", cut_of(j, K - 2));
                        stan::math::check_finite(function, "First cut-point", cut_of(j, 0));
                  }
            }
      }
      if (!include_summand<propto, T_loc, T_cut>::value) {
            return stan::math::var(0.0);
      }
      //// (cut OL2: exact Stock prim/prob/ordered_logistic_lpmf.hpp:144-202 Eigen Array body run chunk-by-chunk
      ////  in fixed chunk-length buffers carved once from the store of the evaluation before the chunk loop)
      namespace ac = ::nico::auto_chunking;
      const long chunk_cap = std::min(N, rows_of_a_chunk);
      double* const cuts_y1_buf = ac::numbers_of_the_evaluation(chunk_cap);
      double* const cuts_y2_buf = ac::numbers_of_the_evaluation(chunk_cap);
      double* const cut1_buf = ac::numbers_of_the_evaluation(chunk_cap);
      double* const cut2_buf = ac::numbers_of_the_evaluation(chunk_cap);
      double* const exp_m_cut1_buf = (lambda_has_vars || cut_has_vars) ? ac::numbers_of_the_evaluation(chunk_cap) : nullptr;
      double* const exp_m_cut2_buf = (lambda_has_vars || cut_has_vars) ? ac::numbers_of_the_evaluation(chunk_cap) : nullptr;
      double* const exp_cuts_diff_buf = (lambda_has_vars || cut_has_vars) ? ac::numbers_of_the_evaluation(chunk_cap) : nullptr;
      double* const d1_buf = (lambda_has_vars || cut_has_vars) ? ac::numbers_of_the_evaluation(chunk_cap) : nullptr;
      double* const d2_buf = (lambda_has_vars || cut_has_vars) ? ac::numbers_of_the_evaluation(chunk_cap) : nullptr;
      double logp = 0.0;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            const long m = e - s;
            for (long k = 0; k < m; k++) {
                  const long i = s + k;
                  const long y_i = y_seq[i];
                  const long j = C_l > 1 ? i : 0;
                  cuts_y1_buf[k] = y_i != K ? cut_of(j, y_i - 1) : INFINITY;
                  cuts_y2_buf[k] = y_i != 1 ? cut_of(j, y_i - 2) : -INFINITY;
            }
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, m);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> cuts_y1(cuts_y1_buf, m);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> cuts_y2(cuts_y2_buf, m);
            Eigen::Map<Eigen::Array<double, -1, 1>> cut2(cut2_buf, m);
            Eigen::Map<Eigen::Array<double, -1, 1>> cut1(cut1_buf, m);
            cut2 = lambda_val - cuts_y2;
            cut1 = lambda_val - cuts_y1;
            const auto m_log_1p_exp_cut1 = (cut1 > 0.0).select(-cut1, 0.0) - (-cut1.abs()).exp().log1p();
            const auto m_log_1p_exp_m_cut2 = (cut2 <= 0.0).select(cut2, 0.0) - (-cut2.abs()).exp().log1p();
            if constexpr (stan::is_vector<T_y>::value) {
                  const Eigen::Map<const Eigen::Array<stan::value_type_t<T_y>, -1, 1>> y_chunk(y_seq.data() + s, m);
                  const auto log1m_exp_cuts_diff
                      = (cut1 - cut2).unaryExpr([](const double v) { return stan::math::log1m_exp(v); });
                  logp += (y_chunk == 1)
                              .select(m_log_1p_exp_cut1,
                                      (y_chunk == static_cast<stan::value_type_t<T_y>>(K))
                                          .select(m_log_1p_exp_m_cut2,
                                                  m_log_1p_exp_m_cut2 + log1m_exp_cuts_diff + m_log_1p_exp_cut1))
                              .sum();
            } else {
                  if (y_seq[0] == 1) {
                        logp += m_log_1p_exp_cut1.sum();
                  } else if (y_seq[0] == K) {
                        logp += m_log_1p_exp_m_cut2.sum();
                  } else {
                        const auto log1m_exp_cuts_diff
                            = (cut1 - cut2).unaryExpr([](const double v) { return stan::math::log1m_exp(v); });
                        logp += (m_log_1p_exp_m_cut2 + log1m_exp_cuts_diff + m_log_1p_exp_cut1).sum();
                  }
            }
            if constexpr (lambda_has_vars || cut_has_vars) {
                  Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_cut1(exp_m_cut1_buf, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_cut2(exp_m_cut2_buf, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> exp_cuts_diff(exp_cuts_diff_buf, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> d1(d1_buf, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> d2(d2_buf, m);
                  exp_m_cut1 = (-cut1).exp();
                  exp_m_cut2 = (-cut2).exp();
                  exp_cuts_diff = (cuts_y2 - cuts_y1).exp();
                  d1 = (cut2 > 0.0).select(exp_m_cut2 / (1.0 + exp_m_cut2), 1.0 / (1.0 + cut2.exp()))
                       - exp_cuts_diff / (exp_cuts_diff - 1.0);
                  d2 = 1.0 / (1.0 - exp_cuts_diff)
                       - (cut1 > 0.0).select(exp_m_cut1 / (1.0 + exp_m_cut1), 1.0 / (1.0 + cut1.exp()));
                  if constexpr (lambda_has_vars) {
                        take_the_partials_of_the_chunk(lambda_o, s, m, d1 - d2);
                  }
                  if constexpr (cut_has_vars) {
                        for (long k = 0; k < m; k++) {
                              const long i = s + k;
                              const long y_i = y_seq[i];
                              const long j = C_l > 1 ? i : 0;
                              if (y_i != K) cut_o.partials[j * (K - 1) + y_i - 1] += d2_buf[k];
                              if (y_i != 1) cut_o.partials[j * (K - 1) + y_i - 2] -= d1_buf[k];
                        }
                  }
            }
      }
      return one_value_of_two_lengths(logp, lambda_o, N, cut_o, C_l * (K - 1));

}

}  // namespace chunked_functions
}  // namespace nico
