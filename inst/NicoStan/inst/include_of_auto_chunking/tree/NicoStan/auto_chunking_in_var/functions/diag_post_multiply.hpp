#pragma once
//// diag_post_multiply of a matrix m1 and a vector m2 (the result a var_value) chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/diag_post_multiply.hpp. The forward:
//// element (i, j) is m1(i, j) * m2(j) (Stan's m1 * m2.asDiagonal()); the reverse: m2.adj(j) += the sum over i of
//// m1(i, j) * g(i, j) (Stan's m1.val().cwiseProduct(ret.adj()).colwise().sum()), m1.adj(i, j) += g(i, j) * m2(j)
//// (Stan's ret.adj() * m2.val().asDiagonal()). The result's values and adjoints sit in the store of the evaluation
//// made once (numbers_of_the_evaluation); the elements are cut by the calculator (chunk_size_of); one node.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_diag_post_multiply_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks m1_;
      matrix_operand_run_by_chunks m2_;
      const double* result_adjoints_;
      const long elements_of_a_chunk_;

      node_of_diag_post_multiply_run_by_chunks(const matrix_operand_run_by_chunks& m1,
                                               const matrix_operand_run_by_chunks& m2,
                                               const double* result_adjoints,
                                               const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            m1_(m1),
            m2_(m2),
            result_adjoints_(result_adjoints),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            const long R = m1_.rows;
            const long elements = m1_.rows * m1_.cols;
            //// (cut DPM2: both operands one piece of numbers: each column segment of a chunk, m1's adds one Map add,
            ////  m2(j)'s a running sum in the same order as the loop below; the same adds in the same order)
            const bool m1_in_one_piece = m1_.nodes == nullptr && m1_.values != nullptr
                                         && (!m1_.has_vars || m1_.adjoints != nullptr);
            const bool m2_in_one_piece = m2_.nodes == nullptr && m2_.values != nullptr
                                         && (!m2_.has_vars || m2_.adjoints != nullptr);
            if (m1_in_one_piece && m2_in_one_piece) {
                  for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                        const long e = std::min(elements, s + elements_of_a_chunk_);
                        long k = s;
                        while (k < e) {
                              const long j = k / R;
                              const long n = std::min(e - k, (j + 1) * R - k);
                              const double* const g = result_adjoints_ + k;
                              if (m2_.has_vars) {
                                    double sum = m2_.adjoints[j];
                                    for (long t = 0; t < n; t++) sum += m1_.values[k + t] * g[t];
                                    m2_.adjoints[j] = sum;
                              }
                              if (m1_.has_vars) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(m1_.adjoints + k, n)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(g, n) * m2_.values[j];
                              }
                              k += n;
                        }
                  }
                  return;
            }
            for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  //// (the row and column of element k, stepped from the first of the chunk, no division an element)
                  long i = s % R;
                  long j = s / R;
                  for (long k = s; k < e; k++, i = (i + 1 == R) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                        const double g = result_adjoints_[k];
                        if (m2_.has_vars) m2_.add_to_the_adjoint(j, m1_.value(k) * g);
                        if (m1_.has_vars) m1_.add_to_the_adjoint(k, g * m2_.value(j));
                  }
            }

      }

};

template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> diag_post_multiply_by_chunks(const T1& m1,
                                                                    const T2& m2) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(m1.rows());
      const long C = static_cast<long>(m1.cols());
      const long elements = R * C;
      //// (the bytes of one element: the operand it is read from, bytes_of_a_row_of, and the result's value and adjoint,
      ////  16, as append_row.hpp:64-67; the fixed 32 of before is gone, agent 032, 25 Nov)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(
          elements, std::max(bytes_of_a_row_of<T1>(), bytes_of_a_row_of<T2>()) + 16);
      matrix_operand_run_by_chunks m1_o = matrix_operand_of(m1);
      matrix_operand_run_by_chunks m2_o = matrix_operand_of(m2);
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      const long m2_size = m2_o.rows * m2_o.cols;
      for (long s = 0; s < m2_size; s += elements_of_a_chunk) {
            fill_the_elements_of(m2_o, m2, s, std::min(m2_size, s + elements_of_a_chunk) - s);
      }
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(m1_o, m1, s, n);
            long i = s % R;
            long j = s / R;
            for (long k = s; k < s + n; k++, i = (i + 1 == R) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                  result_values[k] = m1_o.value(k) * m2_o.value(j);
                  result_adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_diag_post_multiply_run_by_chunks(m1_o, m2_o, result_adjoints, elements_of_a_chunk));
      return stan::math::var_value<ValueOfTheResult>(new stan::math::vari_value<ValueOfTheResult>(
          Eigen::Map<ValueOfTheResult>(result_values, R, C), Eigen::Map<ValueOfTheResult>(result_adjoints, R, C)));

}

}  // namespace chunked_functions
}  // namespace nico
