#pragma once
//// eigenvalues_sym of a K x K matrix of vars run by columns (functions/square_matrix_of_vars_run_by_columns.hpp): Stan's
//// own maths of stan/math/rev/fun/eigenvalues_sym.hpp (the eigenvalues of Eigen's SelfAdjointEigenSolver; its reverse
//// m.adj += V diag(lambda.adj) V^T), the solve in the store, the reverse a chunk of columns at a time
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>

namespace nico {
namespace chunked_functions {

template <typename T>
inline stan::return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T> eigenvalues_sym_by_chunks(const T& m) {

      using result_t = stan::return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T>;
      const stores_of_a_symmetric_eigen s = symmetric_eigen_run_by_columns(m, true, false);
      return result_over_two_stores<result_t>(s.lambda, s.adjoints_of_lambda, s.K, 1);

}

}  // namespace chunked_functions
}  // namespace nico
