#pragma once
//// append_row of two matrices (one of them a var_value) chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/append_row.hpp. The forward: the
//// result's column j is A's column j above B's column j; the reverse: A's adjoints += the result's top rows, B's +=
//// its bottom rows (Stan's arena_A.adj() += vi.adj().topRows(...), arena_B.adj() += vi.adj().bottomRows(...)). The
//// result's values and adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); the
//// elements are cut by the calculator (chunk_size_of); one node. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_append_row_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* result_adjoints_;
      const long elements_;
      const long elements_of_a_chunk_;

      node_of_append_row_run_by_chunks(const matrix_operand_run_by_chunks& a,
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

            const long rows_of_the_result = a_.rows + b_.rows;
            //// (cut AR2: the row and column of k stepped with k, as quad_form.hpp's DIV5, never two integer divisions an
            ////  element; carried across the chunks, the same elements in the same order)
            long i = 0;
            long j = 0;
            for (long s = 0; s < elements_; s += elements_of_a_chunk_) {
                  const long e = std::min(elements_, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        if (i < a_.rows) {
                              if (a_.has_vars) a_.add_to_the_adjoint(i + j * a_.rows, result_adjoints_[k]);
                        } else {
                              if (b_.has_vars) b_.add_to_the_adjoint((i - a_.rows) + j * b_.rows, result_adjoints_[k]);
                        }
                        if (++i == rows_of_the_result) {
                              i = 0;
                              ++j;
                        }
                  }
            }

      }

};

template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> append_row_of_matrices_by_chunks(const T1& A,
                                                                        const T2& B) {

      namespace ac = ::nico::auto_chunking;
      const long rows_of_the_result = static_cast<long>(A.rows() + B.rows());
      const long cols = static_cast<long>(A.cols());
      const long elements = rows_of_the_result * cols;
      //// (the bytes of one element: the operand it is read from, bytes_of_a_row_of, and the result's value and adjoint,
      ////  16, as elementwise_function_run_by_chunks.hpp:74; the fixed 32 of before is gone, agent 025, 25 Nov)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(
          elements, std::max(bytes_of_a_row_of<T1>(), bytes_of_a_row_of<T2>()) + 16);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      //// (the operands' nodes or numbers into their stores chunk by chunk, then the result's elements chunk by chunk)
      const long a_size = a_o.rows * a_o.cols;
      const long b_size = b_o.rows * b_o.cols;
      for (long s = 0; s < a_size; s += elements_of_a_chunk) {
            fill_the_elements_of(a_o, A, s, std::min(a_size, s + elements_of_a_chunk) - s);
      }
      for (long s = 0; s < b_size; s += elements_of_a_chunk) {
            fill_the_elements_of(b_o, B, s, std::min(b_size, s + elements_of_a_chunk) - s);
      }
      //// (cut AR2: the row and column of k stepped with k, never two integer divisions an element)
      long i = 0;
      long j = 0;
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            for (long k = s; k < e; k++) {
                  result_values[k] = (i < a_o.rows) ? a_o.value(i + j * a_o.rows)
                                                    : b_o.value((i - a_o.rows) + j * b_o.rows);
                  result_adjoints[k] = 0.0;
                  if (++i == rows_of_the_result) {
                        i = 0;
                        ++j;
                  }
            }
      }
      (void)(new node_of_append_row_run_by_chunks(a_o, b_o, result_adjoints, elements, elements_of_a_chunk));
      return stan::math::var_value<ValueOfTheResult>(new stan::math::vari_value<ValueOfTheResult>(
          Eigen::Map<ValueOfTheResult>(result_values, rows_of_the_result, cols),
          Eigen::Map<ValueOfTheResult>(result_adjoints, rows_of_the_result, cols)));

}

}  // namespace chunked_functions
}  // namespace nico
