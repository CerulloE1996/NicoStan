#ifndef STAN_MATH_PRIM_FUN_DIAGONAL_HPP
#define STAN_MATH_PRIM_FUN_DIAGONAL_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/entry_points_of_the_connection.hpp>
#endif
#include <stan/math/prim/meta.hpp>

namespace stan {
namespace math {

/**
 * Return a column vector of the diagonal elements of the
 * specified matrix.  The matrix is not required to be square.
 *
 * @tparam T type of the matrix
 * @param m Specified matrix.
 * @return Diagonal of the matrix.
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto diagonal(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::is_plain_var_matrix_v<T>) {
    return ::nico::chunked_var::nico_matrix_diagonal_of(m);
  } else {
#endif
  return m.diagonal();
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
