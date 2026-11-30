#pragma once
//// cumulative_sum chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/rev/fun/cumulative_sum.hpp. The forward: row i the running sum of x's values, first row to last, as
//// Stan's std::partial_sum adds them. The reverse: from the last row back, x.adj(i) += the running sum of the result's
//// adjoints from the last row to i, as Stan's loop (x.adj(i) += res.adj(i); res.adj(i - 1) += res.adj(i)) leaves it.
//// The result's values and adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); the rows
//// are cut by the calculator (rows_of_a_chunk_by_the_calculator, chunk_size_of); one node, made before the result is
//// returned, so its reverse runs after every reader of the result. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cumulative_sum_declared.hpp>
//// (the open rows, batch 0, 25 Nov: the std::vector of vars reads its source as the gather route does)
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_cumulative_sum_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks x_;
      //// (a var_value operand: its own adjoints, added in place; else nullptr and x_ takes them)
      double* adjoints_of_a_var_value_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_cumulative_sum_run_by_chunks(const operand_run_by_chunks& x,
                                           double* adjoints_of_a_var_value,
                                           const double* result_adjoints,
                                           const long rows,
                                           const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            x_(x),
            adjoints_of_a_var_value_(adjoints_of_a_var_value),
            result_adjoints_(result_adjoints),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (rows_ <= 0) return;
            double running = 0.0;
            //// (cut CS1, dba69e16's read PASS 00:0x: the place of x's adds taken once, in add_to_the_adjoint's own order
            ////  (a var_value's adjoints; a replay, replay_adjoints; a block read at stride 1, block_gradient, zeroed where
            ////  first written once with its flag); nullptr keeps add_to_the_adjoint an element)
            double* adds = adjoints_of_a_var_value_;
            //// (cut CS4, EF1's form: a block read at stride 1 is zeroed where first written chunk by chunk, or its
            ////  rows recorded and assigned, in place of CS1's zeroing of the whole read here, once with its flag; the
            ////  other places add, as today)
            bool the_block_assigns = false;
            if (adds == nullptr && x_.has_vars && x_.is_a_column && x_.of_operand == nullptr) {
                  if (x_.replayed_operation >= 0) {
                        adds = x_.replay_adjoints;
                  } else if (x_.reads_the_block && x_.stride == 1) {
                        the_block_assigns = x_.gradient_zeroed_where_first_written == false;
                        adds = x_.block_gradient;
                  }
            }
            //// (cut CS3 b, UN2's: a plain column of nodes, add_to_the_adjoint's own last case, its place chosen once)
            stan::math::vari* const* nodes = nullptr;
            if (adds == nullptr && x_.is_a_column && x_.has_vars && x_.of_operand == nullptr && x_.replayed_operation < 0
                && !x_.reads_the_block && x_.vars == nullptr && x_.plain_adds == nullptr && x_.nodes != nullptr) {
                  nodes = x_.nodes;
            }
            const long last_first_row = ((rows_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_first_row; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  //// (cut CS4: the chunk's block rows assigned when the engine says they are first written here)
                  auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  const bool the_rows_are_assigned
                      = the_block_assigns && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, adds + s, e - s);
                  for (long i = e - 1; i >= s; i--) {
                        running += result_adjoints_[i];
                        // if (adjoints_of_a_var_value_ != nullptr) {
                        //       adjoints_of_a_var_value_[i] += running;
                        // } else {
                        //       x_.add_to_the_adjoint(i, running);
                        // }
                        if (adds != nullptr) {
                              if (the_rows_are_assigned) {
                                    adds[i] = running;
                              } else {
                                    adds[i] += running;
                              }
                        } else if (nodes != nullptr) {
                              nodes[i]->adj_ += running;
                        } else {
                              x_.add_to_the_adjoint(i, running);
                        }
                  }
            }
            //// (cut CS4: every block reader's copy kept in one state, as EC2, EF1, UV1 and OC1 do)
            if (the_block_assigns) x_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
stan::plain_type_t<T> cumulative_sum_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 16);
      //// (cut CS2: kind 1, no store of partials: the reverse adds the running sum straight into x)
      operand_run_by_chunks x_o = operand_of(x, R, 1);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      double running = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, e - s);
            //// (cut CS3 a: the chunk's values through values_of_the_chunk, its case chosen once a chunk, the same values
            ////  value(i) reads, added in the same order)
            const auto x_of_the_chunk = values_of_the_chunk(x_o, x, s, e - s);
            for (long i = s; i < e; i++) {
                  running += x_of_the_chunk[i - s];
                  result_values[i] = running;
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_cumulative_sum_run_by_chunks(x_o, nullptr, result_adjoints, R, rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints)
      //// (cut CR1: hold_the_result_over_two_stores, a column as before (its first branch, the same hold), and a row
      ////  vector of vars, cumulative_sum's other Eigen vector, the transpose of the held column)
      stan::plain_type_t<T> result;
      hold_the_result_over_two_stores(result, result_values, result_adjoints, R, 1);
      return result;

}

template <typename T>
T cumulative_sum_of_a_var_value_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      using value_t = typename std::decay_t<T>::value_type;
      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 32);
      const double* const x_values = x.vi_->val_.data();
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      double running = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  running += x_values[i];
                  result_values[i] = running;
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_cumulative_sum_run_by_chunks(operand_run_by_chunks(), x.vi_->adj_.data(), result_adjoints, R,
                                                      rows_of_a_chunk));
      //// (the result's values and adjoints are the store's: the var_value's node is given maps onto them, which its
      ////  arena_matrix members take as they are (arena_matrix(const Base&)), nothing allocated)
      return T(new stan::math::vari_value<value_t>(Eigen::Map<value_t>(result_values, x.rows(), x.cols()),
                                                   Eigen::Map<value_t>(result_adjoints, x.rows(), x.cols())));

}

//// (the open rows, batch 0, 25 Nov: cumulative_sum of a std::vector of vars, Stan's own maths of
////  stan/math/prim/fun/cumulative_sum.hpp: std::partial_sum with std::plus, element i the running sum of x's first
////  i + 1 elements, each a var of Stan's operator+. The forward adds x's values first to last, chunk by chunk; the
////  reverse is node_of_cumulative_sum_run_by_chunks above, as it is (Stan's chain of operator+ nodes leaves x's adjoint
////  i += the running sum of the result's adjoints from the last element back to i). x is read as the gather route
////  reads a source (its own vars' nodes in the store of the evaluation, a read of the nuisance block, or a read of
////  the parameters); the result is the caller's array, filled in by reference with the engine's held array over the
////  two stores)
template <typename A>
inline void cumulative_sum_of_an_array_by_chunks(A& result,
                                                 const A& x) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 32);
      operand_run_by_chunks x_o = source_of_a_gather(x, R);
      fill_the_nodes_of_a_source(x_o, x, R);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      double running = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  running += x_o.value(i);
                  result_values[i] = running;
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_cumulative_sum_run_by_chunks(x_o, nullptr, result_adjoints, R, rows_of_a_chunk));
      hold_the_result_over_two_stores(result, result_values, result_adjoints, R, 1);

}

}  // namespace chunked_functions
}  // namespace nico
