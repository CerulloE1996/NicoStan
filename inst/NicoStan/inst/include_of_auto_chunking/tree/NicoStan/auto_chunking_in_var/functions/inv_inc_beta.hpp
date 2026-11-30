#pragma once
//// inv_inc_beta of three operands (each a column of vars or numbers, or one number or one var; at least one a column),
//// chunk by chunk, the one design of functions/elementwise_function_of_a_pair_run_by_chunks.hpp with a third operand:
//// the value of each row is Stan's own double inv_inc_beta of stan/math/prim/fun/inv_inc_beta.hpp (its checks, then
//// boost::math::ibeta_inv), and the reverse adds Stan's own partials of stan/math/rev/fun/inv_inc_beta.hpp 66-104 (the
//// callback, term for term) into each var operand, chunk by chunk. The result's values and adjoints and each operand's
//// store sit in the store of the evaluation made once; one node, made before the result is returned.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_inc_beta_declared.hpp>
#include <stan/math/prim/fun/inv_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

class node_of_an_inv_inc_beta_run_by_chunks final : public stan::math::vari {

public:
      //// (cut NE4: the three operand records in the store of the evaluation made once, as NE1 / ED3; held by value
      ////  they made the node about 88 numbers, a request to Stan's arena that the container rule stops during sampling)
      operand_run_by_chunks* operands_ = nullptr;
      const double* result_values_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_an_inv_inc_beta_run_by_chunks(const operand_run_by_chunks& a,
                                            const operand_run_by_chunks& b,
                                            const operand_run_by_chunks& p,
                                            const double* result_values,
                                            const double* result_adjoints,
                                            const long rows,
                                            const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            result_values_(result_values),
            result_adjoints_(result_adjoints),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {

            static_assert(alignof(operand_run_by_chunks) <= alignof(double),
                          "an operand record fits the alignment of the numbers of the store");
            static_assert(std::is_trivially_destructible<operand_run_by_chunks>::value,
                          "an operand record in the store needs no destructor");
            const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                               / sizeof(double));
            double* const place = ::nico::auto_chunking::numbers_of_the_evaluation(3 * numbers_of_a_record);
            operands_ = reinterpret_cast<operand_run_by_chunks*>(place);
            ::new (static_cast<void*>(operands_)) operand_run_by_chunks(a);
            ::new (static_cast<void*>(operands_ + 1)) operand_run_by_chunks(b);
            ::new (static_cast<void*>(operands_ + 2)) operand_run_by_chunks(p);

      }

      //// (one operand's share: a column row by row, one var the sum over the rows)
      static inline void add_the_share(const operand_run_by_chunks& o,
                                       const long i,
                                       const double d,
                                       double& sum) {

            if (o.is_a_column) {
                  o.add_to_the_adjoint(i, d);
            } else {
                  sum += d;
            }

      }

      void chain() final {

            using stan::math::digamma;
            using stan::math::hypergeometric_3F2;
            using stan::math::inc_beta;
            using stan::math::lbeta;
            using stan::math::lgamma;
            using stan::math::log1m;
            const operand_run_by_chunks& a_ = operands_[0];
            const operand_run_by_chunks& b_ = operands_[1];
            const operand_run_by_chunks& p_ = operands_[2];
            double sum_of_a = 0.0;
            double sum_of_b = 0.0;
            double sum_of_p = 0.0;
            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  for (long i = s; i < e; i++) {
                        //// (Stan's own callback, rev/fun/inv_inc_beta.hpp 66-104)
                        const double a_val = a_.value(i);
                        const double b_val = b_.value(i);
                        const double w = result_values_[i];
                        const double g = result_adjoints_[i];
                        double log_w = std::log(w);
                        double log1m_w = log1m(w);
                        double one_m_a = 1 - a_val;
                        double one_m_b = 1 - b_val;
                        double one_m_w = 1 - w;
                        double ap1 = a_val + 1;
                        double bp1 = b_val + 1;
                        double lbeta_ab = lbeta(a_val, b_val);
                        double digamma_apb = digamma(a_val + b_val);
                        if (a_.has_vars) {
                              double da1 = std::exp(one_m_b * log1m_w + one_m_a * log_w);
                              double da2 = a_val * log_w + 2 * lgamma(a_val)
                                           + std::log(hypergeometric_3F2({a_val, a_val, one_m_b}, {ap1, ap1}, w))
                                           - 2 * lgamma(ap1);
                              double da3 = inc_beta(a_val, b_val, w) * std::exp(lbeta_ab)
                                           * (log_w - digamma(a_val) + digamma_apb);
                              add_the_share(a_, i, g * da1 * (std::exp(da2) - da3), sum_of_a);
                        }
                        if (b_.has_vars) {
                              double db1 = (w - 1) * std::exp(-b_val * log1m_w + one_m_a * log_w);
                              double db2 = 2 * lgamma(b_val)
                                           + std::log(hypergeometric_3F2({b_val, b_val, one_m_a}, {bp1, bp1}, one_m_w))
                                           - 2 * lgamma(bp1) + b_val * log1m_w;
                              double db3 = inc_beta(b_val, a_val, one_m_w) * std::exp(lbeta_ab)
                                           * (log1m_w - digamma(b_val) + digamma_apb);
                              add_the_share(b_, i, g * db1 * (std::exp(db2) - db3), sum_of_b);
                        }
                        if (p_.has_vars) {
                              add_the_share(p_, i, g * std::exp(one_m_b * log1m_w + one_m_a * log_w + lbeta_ab),
                                            sum_of_p);
                        }
                  }
            }
            if (a_.has_vars && !a_.is_a_column) a_.node->adj_ += sum_of_a;
            if (b_.has_vars && !b_.is_a_column) b_.node->adj_ += sum_of_b;
            if (p_.has_vars && !p_.is_a_column) p_.node->adj_ += sum_of_p;

      }

};

template <typename A, typename B, typename P>
bool inv_inc_beta_runs_by_chunks(const A& a,
                                 const B& b,
                                 const P& p) {

      if constexpr (is_an_inv_inc_beta_run_by_chunks<A, B, P>()) {
            const long ra = rows_of_an_operand_of_a_pair(a);
            const long rb = rows_of_an_operand_of_a_pair(b);
            const long rp = rows_of_an_operand_of_a_pair(p);
            const long R = ra >= 0 ? ra : (rb >= 0 ? rb : rp);
            if ((ra >= 0 && ra != R) || (rb >= 0 && rb != R) || (rp >= 0 && rp != R)) return false;
            return R > 0 && runs_by_chunks(R) && ::nico::auto_chunking::rows_are_cut(R) && rows_are_read_by_chunks(a)
                   && rows_are_read_by_chunks(b) && rows_are_read_by_chunks(p);
      } else {
            return false;
      }

}

template <typename Result, typename A, typename B, typename P>
Result inv_inc_beta_by_chunks(const A& a,
                              const B& b,
                              const P& p) {

      namespace ac = ::nico::auto_chunking;
      const long ra = rows_of_an_operand_of_a_pair(a);
      const long rb = rows_of_an_operand_of_a_pair(b);
      const long R = ra >= 0 ? ra : (rb >= 0 ? rb : rows_of_an_operand_of_a_pair(p));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(
          R, bytes_of_a_row_of<A>() + bytes_of_a_row_of<B>() + bytes_of_a_row_of<P>() + 16);
      //// (cut KP2b: no stores of partials, the node works them out from the operands' values in the reverse; so a
      ////  column of numbers is kind 3, copied into the store chunk by chunk below, and never read from a gone temporary)
      operand_run_by_chunks a_o = operand_of_a_function_of_a_pair(a, R);
      operand_run_by_chunks b_o = operand_of_a_function_of_a_pair(b, R);
      operand_run_by_chunks p_o = operand_of_a_function_of_a_pair(p, R);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(a_o, a, s, e - s);
            fill_the_rows_of(b_o, b, s, e - s);
            fill_the_rows_of(p_o, p, s, e - s);
            for (long i = s; i < e; i++) {
                  //// (Stan's own double inv_inc_beta: its checks, then boost::math::ibeta_inv)
                  result_values[i] = stan::math::inv_inc_beta(a_o.value(i), b_o.value(i), p_o.value(i));
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_an_inv_inc_beta_run_by_chunks(a_o, b_o, p_o, result_values, result_adjoints, R,
                                                       rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints)
      Result result;
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1), R);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
