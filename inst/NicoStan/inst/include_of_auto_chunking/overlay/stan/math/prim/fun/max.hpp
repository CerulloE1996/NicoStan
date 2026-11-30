#ifndef STAN_MATH_PRIM_FUN_MAX_HPP
#define STAN_MATH_PRIM_FUN_MAX_HPP


#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <algorithm>
#include <vector>

#ifdef NICOSTAN_AUTO_CHUNKING
namespace nico {
namespace chunked_var {

//// the position of the first largest (or smallest) value, read piece by piece (defined with the connection)
template <typename T>
inline Eigen::Index nico_index_of_the_extreme(const T& x,
                                              bool largest);

}  // namespace chunked_var
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Returns the maximum value of the two specified
 * scalar arguments.
 *
 * @tparam T1 type of first argument (must be arithmetic)
 * @tparam T2 type of second argument (must be arithmetic)
 * @param x first argument
 * @param y second argument
 * @return maximum value of the two arguments
 */
template <typename T1, typename T2, require_all_arithmetic_t<T1, T2>* = nullptr>
auto max(T1 x, T2 y) {
  return std::max(x, y);
}

/**
 * Returns the maximum value in the specified
 * matrix, vector, row vector or std vector.
 *
 * @tparam T type of the container
 * @param m specified matrix, vector, row vector or std vector
 * @return maximum value in the container, or -infinity if the
 * container is size zero and the scalar type in container is floating point
 * number
 * @throws <code>std::invalid_argument</code> if the vector is size zero and the
 * scalar type in the container is integer
 */
template <typename T, require_container_t<T>* = nullptr>
inline value_type_t<T> max(const T& m) {
  if (std::is_integral<value_type_t<T>>::value) {
    check_nonzero_size("max", "int vector", m);
  } else if (m.size() == 0) {
    return NEGATIVE_INFTY;
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::is_plain_var_vector_v<T> || ::nico::chunked_var::is_plain_var_matrix_v<T>) {
    if (::nico::chunked_var::nico_is_held(m) || ::nico::chunked_var::nico_takes_over(m)) {
      return ::nico::chunked_var::nico_row_of(m, ::nico::chunked_var::nico_index_of_the_extreme(m, true));
    }
  }
#endif
  return apply_vector_unary<T>::reduce(
      m, [](const auto& x) { return x.maxCoeff(); });
}

}  // namespace math
}  // namespace stan

#endif
