#pragma once
//// inverse of a K x K matrix of vars run by columns (functions/square_matrix_of_vars_run_by_columns.hpp): Stan's own
//// maths of stan/math/rev/fun/inverse.hpp (Eigen's inverse of the values, partialPivLu().inverse(); its reverse
//// m.adj -= R^T R.adj R^T), the LU factor and the inverse in the store, the reverse a chunk of columns at a time
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>

namespace nico {
namespace chunked_functions {

template <typename T>
inline stan::return_var_matrix_t<T> inverse_by_chunks(const T& m) {

      namespace ac = ::nico::auto_chunking;
      using result_t = stan::return_var_matrix_t<T>;
      const long K = static_cast<long>(m.rows());
      //// (cut CC1: a chunk of columns is the calculator's elements of one chunk over K elements a column, as
      ////  lkj_cov_lpdf.hpp :70-72; min(K, a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 16) / std::max(1L, K));
      square_matrix_operand o;
      double* const LU = values_of_a_square_matrix_in_the_store(m, o, columns_of_a_chunk);
      double* const R = ac::numbers_of_the_evaluation(K * K);
      inverse_in_the_store(LU, R, K);
      double* const adjoints_of_R = zeros_in_the_store(K * K, columns_of_a_chunk * K);
      double* const Y = ac::numbers_of_the_evaluation(K * K);
      //// (cut IV1: the LU store, read by nothing after inverse_in_the_store, is the room of the reverse's second
      ////  product, stock's (R^T adjR) R^T whole; no K x n room of a chunk)
      (void)(new node_of_an_inverse_run_by_columns(o, R, adjoints_of_R, Y, LU, K, columns_of_a_chunk));
      return result_over_two_stores<result_t>(R, adjoints_of_R, K, K);

}

}  // namespace chunked_functions
}  // namespace nico
