#pragma once
//// eigendecompose_sym of a K x K matrix of vars run by columns (functions/square_matrix_of_vars_run_by_columns.hpp):
//// Stan's own maths of stan/math/rev/fun/eigendecompose_sym.hpp (the eigenvectors and eigenvalues of Eigen's
//// SelfAdjointEigenSolver; its reverse m.adj += V diag(lambda.adj) V^T + V (F o (V^T V.adj)) V^T), the solve in the
//// store, the reverse a chunk of columns at a time
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <tuple>

namespace nico {
namespace chunked_functions {

template <typename T>
inline std::tuple<stan::return_var_matrix_t<T>, stan::return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T>>
eigendecompose_sym_by_chunks(const T& m) {

      using vectors_t = stan::return_var_matrix_t<T>;
      using values_t = stan::return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T>;
      const stores_of_a_symmetric_eigen s = symmetric_eigen_run_by_columns(m, true, true);
      return std::make_tuple(result_over_two_stores<vectors_t>(s.V, s.adjoints_of_V, s.K, s.K),
                             result_over_two_stores<values_t>(s.lambda, s.adjoints_of_lambda, s.K, 1));

}

}  // namespace chunked_functions
}  // namespace nico
