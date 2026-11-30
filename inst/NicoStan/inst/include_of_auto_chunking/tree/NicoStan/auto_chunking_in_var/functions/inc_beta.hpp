#pragma once
//// inc_beta of a triple (each operand a plain column of numbers or of vars, or one number or one var; at least one a
//// column, at least one with vars), chunk by chunk, the one design of functions/elementwise_function_of_a_pair_run_by_chunks.hpp
//// with a third operand. Stan's own maths: the value of each row is inc_beta(a, b, c) of the doubles
//// (stan/math/prim/fun/inc_beta.hpp:38-43, its not-NaN checks and boost's ibeta); its reverse is
//// internal::inc_beta_vvv_vari::chain() of stan/math/rev/fun/inc_beta.hpp:22-52 term for term (beta_ab = beta(a, b);
//// grad_reg_inc_beta(d_a, d_b, a, b, c, digamma(a), digamma(b), digamma(a + b), beta_ab); a.adj += adj * d_a;
//// b.adj += adj * d_b; c.adj += adj * exp((b - 1) log1p(-c) + (a - 1) log(c)) / beta_ab for 0 < c < 1, else
//// adj * pow(1 - c, b - 1) * pow(c, a - 1) / beta_ab), each partial taken only for an operand with vars. The result's
//// values and adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); the result is a
//// handle onto them. One node, made before the result is returned: its reverse adds the result's adjoint times each
//// partial into each var operand (a column row by row; one var takes the sum over the rows), chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inc_beta_declared.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

class node_of_inc_beta_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks a_;
      operand_run_by_chunks b_;
      operand_run_by_chunks c_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_inc_beta_run_by_chunks(const operand_run_by_chunks& a,
                                     const operand_run_by_chunks& b,
                                     const operand_run_by_chunks& c,
                                     const double* result_adjoints,
                                     const long rows,
                                     const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            c_(c),
            result_adjoints_(result_adjoints),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            double sum_of_a = 0.0;
            double sum_of_b = 0.0;
            double sum_of_c = 0.0;
            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  for (long i = s; i < e; i++) {
                        const double adj = result_adjoints_[i];
                        const double av = a_.value(i);
                        const double bv = b_.value(i);
                        const double cv = c_.value(i);
                        const double beta_ab = stan::math::beta(av, bv);
                        if (a_.has_vars || b_.has_vars) {
                              double d_a;
                              double d_b;
                              stan::math::grad_reg_inc_beta(d_a, d_b, av, bv, cv, stan::math::digamma(av),
                                                            stan::math::digamma(bv), stan::math::digamma(av + bv),
                                                            beta_ab);
                              if (a_.has_vars) {
                                    if (a_.is_a_column) {
                                          a_.add_to_the_adjoint(i, adj * d_a);
                                    } else {
                                          sum_of_a += adj * d_a;
                                    }
                              }
                              if (b_.has_vars) {
                                    if (b_.is_a_column) {
                                          b_.add_to_the_adjoint(i, adj * d_b);
                                    } else {
                                          sum_of_b += adj * d_b;
                                    }
                              }
                        }
                        if (c_.has_vars) {
                              const double d = adj * std::pow(1 - cv, bv - 1) * std::pow(cv, av - 1) / beta_ab;
                              if (c_.is_a_column) {
                                    c_.add_to_the_adjoint(i, d);
                              } else {
                                    sum_of_c += d;
                              }
                        }
                  }
            }
            if (a_.has_vars && !a_.is_a_column) a_.node->adj_ += sum_of_a;
            if (b_.has_vars && !b_.is_a_column) b_.node->adj_ += sum_of_b;
            if (c_.has_vars && !c_.is_a_column) c_.node->adj_ += sum_of_c;

      }

};

//// (a, b and c: each a plain column of vars or numbers, read by chunks, or one number or one var; the columns of the
////  same rows, more than min(50, chunk_size) of them, cut, and at least one operand with vars)
template <typename A, typename B, typename C>
bool inc_beta_runs_by_chunks(const A& a,
                             const B& b,
                             const C& c) {

      if constexpr (is_a_triple_of_inc_beta_run_by_chunks<A, B, C>()) {
            const long ra = rows_of_an_operand_of_a_pair(a);
            const long rb = rows_of_an_operand_of_a_pair(b);
            const long rc = rows_of_an_operand_of_a_pair(c);
            const long R = ra >= 0 ? ra : (rb >= 0 ? rb : rc);
            if ((ra >= 0 && ra != R) || (rb >= 0 && rb != R) || (rc >= 0 && rc != R)) return false;
            return R > 0 && runs_by_chunks(R) && ::nico::auto_chunking::rows_are_cut(R) && rows_are_read_by_chunks(a)
                   && rows_are_read_by_chunks(b) && rows_are_read_by_chunks(c);
      } else {
            return false;
      }

}

//// (Result: the plain column of vars Stan's own call returns)
template <typename Result, typename A, typename B, typename C>
Result inc_beta_by_chunks(const A& a,
                          const B& b,
                          const C& c) {

      namespace ac = ::nico::auto_chunking;
      const long ra = rows_of_an_operand_of_a_pair(a);
      const long rb = rows_of_an_operand_of_a_pair(b);
      const long R = ra >= 0 ? ra : (rb >= 0 ? rb : rows_of_an_operand_of_a_pair(c));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(
          R, bytes_of_a_row_of<A>() + bytes_of_a_row_of<B>() + bytes_of_a_row_of<C>() + 16);
      //// (cut KP2b: no stores of partials, the node works them out from the operands' values in the reverse; so a
      ////  column of numbers is kind 3, copied into the store chunk by chunk below, and never read from a gone temporary)
      operand_run_by_chunks a_o = operand_of_a_function_of_a_pair(a, R);
      operand_run_by_chunks b_o = operand_of_a_function_of_a_pair(b, R);
      operand_run_by_chunks c_o = operand_of_a_function_of_a_pair(c, R);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(a_o, a, s, e - s);
            fill_the_rows_of(b_o, b, s, e - s);
            fill_the_rows_of(c_o, c, s, e - s);
            for (long i = s; i < e; i++) {
                  //// (Stan's own value of the row, prim/fun/inc_beta.hpp:38-43)
                  result_values[i] = stan::math::inc_beta(a_o.value(i), b_o.value(i), c_o.value(i));
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_inc_beta_run_by_chunks(a_o, b_o, c_o, result_adjoints, R, rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints)
      Result result;
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1), R);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
