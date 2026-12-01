#pragma once
//// diag_pre_multiply of a vector m1 and a matrix m2 (the result a var_value) chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/diag_pre_multiply.hpp. The forward:
//// element (i, j) is m1(i) * m2(i, j) (Stan's m1.asDiagonal() * m2); the reverse: m1.adj(i) += the sum over j of
//// m2(i, j) * g(i, j) (Stan's m2.val().cwiseProduct(ret.adj()).rowwise().sum()), m2.adj(i, j) += m1(i) * g(i, j)
//// (Stan's m1.val().asDiagonal() * ret.adj()). The result's values and adjoints sit in the store of the evaluation
//// made once (numbers_of_the_evaluation); the elements are cut by the calculator (chunk_size_of); one node.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_diag_pre_multiply_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks m1_;
      matrix_operand_run_by_chunks m2_;
      const double* result_adjoints_;
      const long elements_of_a_chunk_;

      node_of_diag_pre_multiply_run_by_chunks(const matrix_operand_run_by_chunks& m1,
                                              const matrix_operand_run_by_chunks& m2,
                                              const double* result_adjoints,
                                              const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            m1_(m1),
            m2_(m2),
            result_adjoints_(result_adjoints),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            const long R = m2_.rows;
            const long elements = m2_.rows * m2_.cols;
            //// (cut DPM1: both operands one piece of numbers: each column segment of a chunk two adds of Maps, as
            ////  stock's two Eigen expressions; the same one add an element per operand, in the same order)
            const bool m1_in_one_piece = m1_.nodes == nullptr && m1_.values != nullptr
                                         && (!m1_.has_vars || m1_.adjoints != nullptr);
            const bool m2_in_one_piece = m2_.nodes == nullptr && m2_.values != nullptr
                                         && (!m2_.has_vars || m2_.adjoints != nullptr);
            if (m1_in_one_piece && m2_in_one_piece) {
                  for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                        const long e = std::min(elements, s + elements_of_a_chunk_);
                        long k = s;
                        while (k < e) {
                              const long i0 = k % R;
                              const long n = std::min(e - k, R - i0);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> g(result_adjoints_ + k, n);
                              if (m1_.has_vars) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(m1_.adjoints + i0, n)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(m2_.values + k, n) * g;
                              }
                              if (m2_.has_vars) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(m2_.adjoints + k, n)
                                        += Eigen::Map<const Eigen::Array<double, -1, 1>>(m1_.values + i0, n) * g;
                              }
                              k += n;
                        }
                  }
                  return;
            }
            for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  //// (the row of element k, stepped from the first of the chunk, no remainder a element)
                  long i = s % R;
                  for (long k = s; k < e; k++, i = (i + 1 == R) ? 0 : i + 1) {
                        const double g = result_adjoints_[k];
                        if (m1_.has_vars) m1_.add_to_the_adjoint(i, m2_.value(k) * g);
                        if (m2_.has_vars) m2_.add_to_the_adjoint(k, m1_.value(i) * g);
                  }
            }

      }

};

template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> diag_pre_multiply_by_chunks(const T1& m1,
                                                                   const T2& m2) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(m2.rows());
      const long C = static_cast<long>(m2.cols());
      const long elements = R * C;
      //// (the bytes of one element: the operand it is read from, bytes_of_a_row_of, and the result's value and adjoint,
      ////  16, as append_row.hpp:64-67; the fixed 32 of before is gone, agent 032, 25 Nov)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(
          elements, std::max(bytes_of_a_row_of<T1>(), bytes_of_a_row_of<T2>()) + 16);
      matrix_operand_run_by_chunks m1_o = matrix_operand_of(m1);
      matrix_operand_run_by_chunks m2_o = matrix_operand_of(m2);
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      const long m1_size = m1_o.rows * m1_o.cols;
      for (long s = 0; s < m1_size; s += elements_of_a_chunk) {
            fill_the_elements_of(m1_o, m1, s, std::min(m1_size, s + elements_of_a_chunk) - s);
      }
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(m2_o, m2, s, n);
            long i = s % R;
            for (long k = s; k < s + n; k++, i = (i + 1 == R) ? 0 : i + 1) {
                  result_values[k] = m1_o.value(i) * m2_o.value(k);
                  result_adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_diag_pre_multiply_run_by_chunks(m1_o, m2_o, result_adjoints, elements_of_a_chunk));
      return stan::math::var_value<ValueOfTheResult>(new stan::math::vari_value<ValueOfTheResult>(
          Eigen::Map<ValueOfTheResult>(result_values, R, C), Eigen::Map<ValueOfTheResult>(result_adjoints, R, C)));

}

}  // namespace chunked_functions
}  // namespace nico
