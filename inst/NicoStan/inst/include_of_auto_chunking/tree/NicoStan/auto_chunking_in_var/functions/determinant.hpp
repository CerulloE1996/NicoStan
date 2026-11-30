#pragma once
//// determinant of a square matrix of vars chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/rev/fun/determinant.hpp. The forward: m's values into the store of the evaluation
//// chunk by chunk (column-major, element k); Stan's arena_m.val().partialPivLu() as Eigen's own body of it
//// (Eigen/src/LU/PartialPivLU.h: internal::partial_lu_inplace on the K x K store, its K row transpositions in the
//// store, so neither the factor nor its pivots is a new container); Stan's m_lu.inverse().transpose() as Eigen's own
//// PartialPivLU::_solve_impl of the identity (rows swapped by the transpositions, then the unit-lower and the upper
//// triangular solves in place) into a second K x K piece of the store, then transposed in place; the value
//// m_lu.determinant() (Eigen's m_det_p times the product of the factor's diagonal). The reverse, as Stan's callback:
//// arena_m.adj() += (det.adj() * det.val()) * inverse transpose, chunk by chunk over the elements. One node.
//// Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/determinant_declared.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <Eigen/LU>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_determinant_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks m_;
      const double* inverse_transpose_;
      const long elements_;
      const long elements_of_a_chunk_;

      node_of_determinant_run_by_chunks(const double value,
                                        const matrix_operand_run_by_chunks& m,
                                        const double* inverse_transpose,
                                        const long elements,
                                        const long elements_of_a_chunk)
          : stan::math::vari(value),
            m_(m),
            inverse_transpose_(inverse_transpose),
            elements_(elements),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            //// (Stan's arena_m.adj() += (det.adj() * det.val()) * arena_m_inv_transpose)
            const double f = adj_ * val_;
            for (long s = 0; s < elements_; s += elements_of_a_chunk_) {
                  const long e = std::min(elements_, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) m_.add_to_the_adjoint(k, f * inverse_transpose_[k]);
            }

      }

};

template <typename T>
stan::math::var determinant_by_chunks(const T& m) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("determinant", "m", m);
      const long K = static_cast<long>(m.rows());
      const long elements = K * K;
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      matrix_operand_run_by_chunks m_o = matrix_operand_of(m);
      double* const lu_store = ac::numbers_of_the_evaluation(elements);
      double* const inverse_transpose = ac::numbers_of_the_evaluation(elements);
      //// (K row transpositions, each an int, in K numbers of the store: an int takes no more room than a double)
      int* const transpositions_store = reinterpret_cast<int*>(ac::numbers_of_the_evaluation(K));
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(m_o, m, s, n);
            for (long k = s; k < s + n; k++) lu_store[k] = m_o.value(k);
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1>> lu(lu_store, K, K);
      //// (Eigen's own partial_lu_inplace body (Eigen/src/LU/PartialPivLU.h:505-519) on the store's pointers: its call of
      ////  partial_lu_impl<double, ColMajor, int>::blocked_lu, the pivots written into the store)
      int number_of_transpositions = 0;
      Eigen::internal::partial_lu_impl<double, Eigen::ColMajor, int>::blocked_lu(
          K, K, lu_store, K, transpositions_store, number_of_transpositions);
      //// (Eigen's PartialPivLU::determinant: m_det_p * m_lu.diagonal().prod())
      const double det = ((number_of_transpositions % 2) ? -1.0 : 1.0) * lu.diagonal().prod();
      //// (Eigen's PartialPivLU::_solve_impl of the identity: dst = P * I, then L and U solved in place)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> inverse_of_m(inverse_transpose, K, K);
      inverse_of_m.setIdentity();
      for (long k = 0; k < K; k++) {
            const long j = static_cast<long>(transpositions_store[k]);
            if (j != k) inverse_of_m.row(k).swap(inverse_of_m.row(j));
      }
      lu.template triangularView<Eigen::UnitLower>().solveInPlace(inverse_of_m);
      lu.template triangularView<Eigen::Upper>().solveInPlace(inverse_of_m);
      inverse_of_m.transposeInPlace();
      return stan::math::var(new node_of_determinant_run_by_chunks(det, m_o, inverse_transpose, elements,
                                                                   elements_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
