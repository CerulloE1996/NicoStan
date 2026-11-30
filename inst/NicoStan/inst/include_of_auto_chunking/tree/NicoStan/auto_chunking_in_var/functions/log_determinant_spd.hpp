#pragma once
//// log_determinant_spd of a square matrix chunk by chunk (agent 090, 25 Nov; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/log_determinant_spd.hpp (and
//// prim/fun/log_determinant_spd.hpp for numbers). The forward: M's values into the store of the evaluation chunk by
//// chunk (column-major, element k, as functions/log_determinant.hpp, agent 047, reads them); Stan's own check_symmetric
//// on those values; Stan's M_d.ldlt() as the tree's own ldlt_of_the_held_numbers (stan/math/prim/fun/LDLT_factor.hpp
//// 71-210: Eigen's own in-place LDLT routine and Eigen's own solve, its factor, transpositions and work vector in
//// blocks of the storage made once); Stan's two failure messages in Stan's order; the inverse of M (Stan's
//// M_d.setIdentity(); M_ldlt.solveInPlace(M_d)) solved a chunk of columns at a time into a K x K piece of the store, then
//// transposed in place there (Stan's to_arena(M_d.transpose())); the value sum(log(vectorD)) a chunk of the diagonal
//// at a time. The reverse is Stan's arena_M.adj() += log_det.adj() * arena_M_inv_transpose, chunk by chunk over the
//// elements, through agent 047's node_of_log_determinant_run_by_chunks (functions/log_determinant.hpp), not a new
//// node. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_spd_declared.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <algorithm>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (sum(log(vectorD)) of an LDLT, a chunk of the K diagonal numbers at a time, each chunk Eigen's own sum of logs)
template <typename L>
inline double sum_of_the_log_of_the_diagonal_by_chunks(const L& ldlt,
                                                       const long K) {

      const long numbers_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, 8);
      double log_det = 0.0;
      for (long s = 0; s < K; s += numbers_of_a_chunk) {
            const long n = std::min(K, s + numbers_of_a_chunk) - s;
            log_det += ldlt.vectorD().segment(s, n).array().log().sum();
      }
      return log_det;

}

//// (the inverse of the factored matrix, Stan's X.setIdentity(); ldlt.solveInPlace(X), solved a chunk of columns at a
////  time in the K x K piece X of the store; each column's solve is Eigen's own _solve_impl on that column)
template <typename L>
inline void inverse_by_the_ldlt_a_chunk_of_columns_at_a_time(const L& ldlt,
                                                             double* X,
                                                             const long K) {

      //// (cut CC3: the calculator's elements of one chunk over K elements a column, as CC1; min(K, a chunk's
      ////  elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 16) / std::max(1L, K));
      Eigen::Map<Eigen::Matrix<double, -1, -1>> x(X, K, K);
      for (long c0 = 0; c0 < K; c0 += columns_of_a_chunk) {
            const long n = std::min(K, c0 + columns_of_a_chunk) - c0;
            auto columns = x.middleCols(c0, n);
            columns.setZero();
            for (long jj = 0; jj < n; jj++) columns.coeffRef(c0 + jj, jj) = 1.0;
            ldlt.solveInPlace(columns);
      }

}

//// (M a square matrix of more than min(50, chunk_size) elements: of vars, the node; of numbers, the number)
template <typename T>
std::conditional_t<stan::is_var<stan::scalar_type_t<std::decay_t<T>>>::value, stan::math::var, double>
log_determinant_spd_by_chunks(const T& M) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool of_vars = stan::is_var<stan::scalar_type_t<std::decay_t<T>>>::value;
      const long K = static_cast<long>(M.rows());
      const long elements = K * static_cast<long>(M.cols());
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      matrix_operand_run_by_chunks m_o = matrix_operand_of(M);
      double* const values = ac::numbers_of_the_evaluation(elements);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(m_o, M, s, n);
            for (long k = s; k < s + n; k++) values[k] = m_o.value(k);
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> M_values(values, K, static_cast<long>(M.cols()));
      if constexpr (!of_vars) {
            //// (prim/fun/log_determinant_spd.hpp: check_symmetric, then sum(log(m_ref.ldlt().vectorD().array())))
            stan::math::check_symmetric("log_determinant_spd", "m", M_values);
            const stan::math::internal::ldlt_of_the_held_numbers<Eigen::Matrix<double, -1, -1>> ldlt(M_values);
            return sum_of_the_log_of_the_diagonal_by_chunks(ldlt, K);
      } else {
            //// (rev/fun/log_determinant_spd.hpp, in Stan's order)
            stan::math::check_symmetric("log_determinant", "M", M_values);
            const stan::math::internal::ldlt_of_the_held_numbers<Eigen::Matrix<double, -1, -1>> ldlt(M_values);
            if (ldlt.info() != Eigen::Success) {
                  constexpr double y = 0;
                  stan::math::throw_domain_error("log_determinant_spd", "matrix argument", y,
                                                 "failed LDLT factorization");
            }
            double* const inverse_transpose = ac::numbers_of_the_evaluation(elements);
            inverse_by_the_ldlt_a_chunk_of_columns_at_a_time(ldlt, inverse_transpose, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>>(inverse_transpose, K, K).transposeInPlace();
            if (ldlt.isNegative() || (ldlt.vectorD().array() <= 1e-16).any()) {
                  constexpr double y = 0;
                  stan::math::throw_domain_error("log_determinant_spd", "matrix argument", y,
                                                 "matrix is negative definite");
            }
            const double log_det = sum_of_the_log_of_the_diagonal_by_chunks(ldlt, K);
            return stan::math::var(new node_of_log_determinant_run_by_chunks(log_det, m_o, inverse_transpose, elements,
                                                                             elements_of_a_chunk));
      }

}

}  // namespace chunked_functions
}  // namespace nico
