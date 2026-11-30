#ifndef STAN_MATH_PRIM_FUN_ASSIGN_HPP
#define STAN_MATH_PRIM_FUN_ASSIGN_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif
namespace stan {
namespace math {

/**
 * Helper function to return the matrix size as either "dynamic" or "1".
 *
 * @tparam N Eigen matrix size specification
 * @param o output stream
 */
template <int N>
inline void print_mat_size(std::ostream& o) {
  if (N == -1) {
    o << "dynamically sized";
  } else {
    o << N;
  }
}

/**
 * Copy the right-hand side's value to the left-hand side
 * variable.
 *
 * The <code>assign()</code> function is overloaded.  This
 * instance will match arguments where the right-hand side is
 * assignable to the left and they are not both
 * <code>std::vector</code> or <code>Eigen::Matrix</code> types.
 *
 * @tparam T_lhs Type of left-hand side.
 * @tparam T_rhs Type of right-hand side.
 * @param x Left-hand side.
 * @param y Right-hand side.
 */
template <typename T_lhs, typename T_rhs,
          require_all_stan_scalar_t<T_lhs, T_rhs>* = nullptr>
inline void assign(T_lhs& x, const T_rhs& y) {
  x = y;
}

/**
 * Copy the right-hand side's value to the left-hand side
 * variable.
 *
 * The <code>assign()</code> function is overloaded.  This
 * instance will be called for arguments that are both
 * <code>Eigen::Matrix</code> types.
 *
 * @tparam T_lhs type of the left-hand side matrix
 * @tparam T_rhs type of the right-hand side matrix
 *
 * @param x Left-hand side matrix.
 * @param y Right-hand side matrix.
 * @throw std::invalid_argument if sizes do not match.
 */
template <typename T_lhs, typename T_rhs,
          require_all_eigen_t<T_lhs, T_rhs>* = nullptr>
inline void assign(T_lhs&& x, const T_rhs& y) {
  check_matching_dims("assign", "left-hand-side", x, "right-hand-side", y);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T_lhs>, std::decay_t<T_rhs>>::value
                && std::is_same<value_type_t<T_lhs>,
                                stan::math::var_value<double>>::value) {
    x = y;
    return;
  }
#endif
  x = y.template cast<value_type_t<T_lhs>>();
}

/**
 * Copy the right-hand side's value to the left-hand side
 * variable.
 *
 * The <code>assign()</code> function is overloaded.  This
 * instance will be called for arguments that are both
 * <code>std::vector</code>, and will call <code>assign()</code>
 * element-by element.
 *
 * For example, a <code>std::vector&lt;int&gt;</code> can be
 * assigned to a <code>std::vector&lt;double&gt;</code> using this
 * function.
 *
 * @tparam T_lhs type of elements in the left-hand side vector
 * @tparam T_rhs type of elements in the right-hand side vector
 * @param x Left-hand side vector.
 * @param y Right-hand side vector.
 * @throw std::invalid_argument if sizes do not match.
 */
template <typename T_lhs, typename T_rhs>
inline void assign(std::vector<T_lhs>& x, const std::vector<T_rhs>& y) {
  check_matching_sizes("assign", "left-hand side", x, "right-hand side", y);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T_lhs, stan::math::var_value<double>>::value
                && std::is_same<T_rhs, stan::math::var_value<double>>::value) {
    const Eigen::Index sz = static_cast<Eigen::Index>(y.size());
    if (sz > 0 && ::nico::auto_chunking::buffer_can_wait(sz)
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(sz))
        && (::nico::auto_chunking::is_a_held_op_array(y)
            || ::nico::auto_chunking::is_a_nuisance_array(y))) {
      x = to_array_1d(to_vector(y));
      return;
    }
  }
#endif
  for (size_t i = 0; i < x.size(); ++i) {
    assign(x[i], y[i]);
  }
}

}  // namespace math
}  // namespace stan

#endif
