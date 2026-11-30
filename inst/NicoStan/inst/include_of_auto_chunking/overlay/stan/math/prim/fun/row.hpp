#ifndef STAN_MATH_PRIM_FUN_ROW_HPP
#define STAN_MATH_PRIM_FUN_ROW_HPP

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/entry_points_of_the_connection.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the specified row of the specified matrix, using
 * start-at-1 indexing.
 *
 * This is equivalent to calling <code>m.row(i - 1)</code> and
 * assigning the resulting template expression to a row vector.
 *
 * @tparam T type of the matrix
 * @param m Matrix.
 * @param i Row index (count from 1).
 * @return Specified row of the matrix.
 * @throw std::out_of_range if i is out of range.
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto row(const T& m, size_t i) {
  check_row_index("row", "i", m, i);

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::is_plain_var_matrix_v<T>) {
    return ::nico::chunked_var::nico_matrix_row_of(m, i - 1);
  } else {
#endif
  return m.row(i - 1);
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
