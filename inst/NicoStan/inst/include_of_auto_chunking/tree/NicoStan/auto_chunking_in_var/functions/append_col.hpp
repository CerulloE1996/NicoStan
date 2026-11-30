#pragma once
//// append_col of two matrices (one of them a var_value) chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/append_col.hpp. The forward: the
//// result is A's columns then B's, so in column-major order A's elements then B's; the reverse: A's adjoints += the
//// result's left columns, B's += its right columns (Stan's arena_A.adj() += vi.adj().leftCols(...),
//// arena_B.adj() += vi.adj().rightCols(...)). The result's values and adjoints sit in the store of the evaluation made
//// once (numbers_of_the_evaluation); the elements are cut by the calculator (chunk_size_of); one node.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_append_col_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* result_adjoints_;
      const long elements_;
      const long elements_of_a_chunk_;

      node_of_append_col_run_by_chunks(const matrix_operand_run_by_chunks& a,
                                       const matrix_operand_run_by_chunks& b,
                                       const double* result_adjoints,
                                       const long elements,
                                       const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            result_adjoints_(result_adjoints),
            elements_(elements),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            //// (A's elements, then B's: the same adds, with the nodes test taken once a chunk, not once an element)
            const long a_size = a_.rows * a_.cols;
            const long b_size = b_.rows * b_.cols;
            if (a_.has_vars) {
                  for (long s = 0; s < a_size; s += elements_of_a_chunk_) {
                        const long e = std::min(a_size, s + elements_of_a_chunk_);
                        if (a_.nodes != nullptr) {
                              for (long k = s; k < e; k++) a_.nodes[k]->adj_ += result_adjoints_[k];
                        } else if (a_.adjoints != nullptr) {
                              for (long k = s; k < e; k++) a_.adjoints[k] += result_adjoints_[k];
                        }
                  }
            }
            if (b_.has_vars) {
                  for (long s = 0; s < b_size; s += elements_of_a_chunk_) {
                        const long e = std::min(b_size, s + elements_of_a_chunk_);
                        if (b_.nodes != nullptr) {
                              for (long k = s; k < e; k++) b_.nodes[k]->adj_ += result_adjoints_[a_size + k];
                        } else if (b_.adjoints != nullptr) {
                              for (long k = s; k < e; k++) b_.adjoints[k] += result_adjoints_[a_size + k];
                        }
                  }
            }

      }

};

template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> append_col_of_matrices_by_chunks(const T1& A,
                                                                        const T2& B) {

      namespace ac = ::nico::auto_chunking;
      const long rows = static_cast<long>(A.rows());
      const long cols_of_the_result = static_cast<long>(A.cols() + B.cols());
      const long elements = rows * cols_of_the_result;
      //// (the bytes of one element: the operand it is read from, bytes_of_a_row_of, and the result's value and adjoint,
      ////  16, as elementwise_function_run_by_chunks.hpp:74; the fixed 32 of before is gone, agent 025, 25 Nov)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(
          elements, std::max(bytes_of_a_row_of<T1>(), bytes_of_a_row_of<T2>()) + 16);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      const long a_size = a_o.rows * a_o.cols;
      const long b_size = b_o.rows * b_o.cols;
      for (long s = 0; s < a_size; s += elements_of_a_chunk) {
            fill_the_elements_of(a_o, A, s, std::min(a_size, s + elements_of_a_chunk) - s);
      }
      for (long s = 0; s < b_size; s += elements_of_a_chunk) {
            fill_the_elements_of(b_o, B, s, std::min(b_size, s + elements_of_a_chunk) - s);
      }
      //// (A's elements, then B's: the same values, with the nodes test taken once a chunk, not once an element)
      for (long s = 0; s < a_size; s += elements_of_a_chunk) {
            const long e = std::min(a_size, s + elements_of_a_chunk);
            if (a_o.nodes != nullptr) {
                  for (long k = s; k < e; k++) result_values[k] = a_o.nodes[k]->val_;
            } else {
                  for (long k = s; k < e; k++) result_values[k] = a_o.values[k];
            }
            for (long k = s; k < e; k++) result_adjoints[k] = 0.0;
      }
      for (long s = 0; s < b_size; s += elements_of_a_chunk) {
            const long e = std::min(b_size, s + elements_of_a_chunk);
            if (b_o.nodes != nullptr) {
                  for (long k = s; k < e; k++) result_values[a_size + k] = b_o.nodes[k]->val_;
            } else {
                  for (long k = s; k < e; k++) result_values[a_size + k] = b_o.values[k];
            }
            for (long k = s; k < e; k++) result_adjoints[a_size + k] = 0.0;
      }
      (void)(new node_of_append_col_run_by_chunks(a_o, b_o, result_adjoints, elements, elements_of_a_chunk));
      return stan::math::var_value<ValueOfTheResult>(new stan::math::vari_value<ValueOfTheResult>(
          Eigen::Map<ValueOfTheResult>(result_values, rows, cols_of_the_result),
          Eigen::Map<ValueOfTheResult>(result_adjoints, rows, cols_of_the_result)));

}

}  // namespace chunked_functions
}  // namespace nico
