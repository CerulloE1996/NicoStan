#pragma once
//// eigenvectors_sym of a K x K matrix of vars run by columns (functions/square_matrix_of_vars_run_by_columns.hpp):
//// Stan's own maths of stan/math/rev/fun/eigenvectors_sym.hpp (the eigenvectors of Eigen's SelfAdjointEigenSolver; its
//// reverse m.adj += V (F o (V^T V.adj)) V^T, F(i, j) = 1 / (lambda_j - lambda_i) off the diagonal), the solve in the
//// store, the reverse a chunk of columns at a time
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>

namespace nico {
namespace chunked_functions {

template <typename T>
inline stan::return_var_matrix_t<T> eigenvectors_sym_by_chunks(const T& m) {

      using result_t = stan::return_var_matrix_t<T>;
      const stores_of_a_symmetric_eigen s = symmetric_eigen_run_by_columns(m, false, true);
      return result_over_two_stores<result_t>(s.V, s.adjoints_of_V, s.K, s.K);

}

}  // namespace chunked_functions
}  // namespace nico
