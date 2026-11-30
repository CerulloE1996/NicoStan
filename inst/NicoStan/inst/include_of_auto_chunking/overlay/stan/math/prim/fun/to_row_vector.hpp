#ifndef STAN_MATH_PRIM_FUN_TO_ROW_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_TO_ROW_VECTOR_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/entry_points_of_the_connection.hpp>
#endif

namespace stan {
namespace math {

// row_vector to_row_vector(matrix)
// row_vector to_row_vector(vector)
// row_vector to_row_vector(row_vector)
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, 1, -1> to_row_vector(
    const EigMat& matrix) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// held: all its values in column-major order, a view of them when cut
  if constexpr (::nico::chunked_var::is_var_vector_or_its_transpose_v<EigMat>
                || ::nico::chunked_var::is_plain_var_matrix_v<EigMat>) {
    if (::nico::chunked_var::nico_is_held(matrix)) {
      return ::nico::chunked_var::nico_values_as<
          Eigen::Matrix<value_type_t<EigMat>, 1, -1>>(matrix);
    }
  }
#endif
  using T = value_type_t<EigMat>;
  Eigen::Matrix<T, 1, -1> res(matrix.size());
  Eigen::Map<
      Eigen::Matrix<T, EigMat::RowsAtCompileTime, EigMat::ColsAtCompileTime>>
      res_map(res.data(), matrix.rows(), matrix.cols());
  res_map = matrix;
  return res;
}

// row_vector to_row_vector(real[])
template <typename T>
inline Eigen::Matrix<T, 1, -1> to_row_vector(
    const std::vector<T>& vec) {
  return Eigen::Matrix<T, 1, -1>::Map(vec.data(), vec.size());
}

// row_vector to_row_vector(int[])
inline Eigen::Matrix<double, 1, -1> to_row_vector(
    const std::vector<int>& vec) {
  int C = vec.size();
  Eigen::Matrix<double, 1, -1> result(C);
  for (int i = 0; i < C; i++) {
    result(i) = vec[i];
  }
  return result;
}

}  // namespace math
}  // namespace stan
#endif
