#ifndef STAN_MATH_PRIM_FUN_RANK_HPP
#define STAN_MATH_PRIM_FUN_RANK_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>

#ifdef NICOSTAN_AUTO_CHUNKING
namespace nico {
namespace chunked_var {

//// the number of values less than the value at position s, read piece by piece (defined with the connection)
template <typename T>
inline int nico_number_of_values_below(const T& x,
                                       Eigen::Index s);

}  // namespace chunked_var
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Return the number of components of v less than v[s].
 *
 * @tparam C container type
 * @param[in] v input vector
 * @param[in] s position in vector
 * @return number of components of v less than v[s].
 * @throw std::out_of_range if s is out of range.
 */
template <typename C, require_container_t<C>* = nullptr>
inline int rank(const C& v, int s) {
  check_range("rank", "v", v.size(), s);
  --s;  // adjust for indexing by one
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::is_plain_var_vector_v<C> || ::nico::chunked_var::is_plain_var_matrix_v<C>) {
    if (::nico::chunked_var::nico_is_held(v) || ::nico::chunked_var::nico_takes_over(v)) {
      return ::nico::chunked_var::nico_number_of_values_below(v, s);
    }
  }
#endif
  return apply_vector_unary<C>::reduce(v, [s](const auto& vec) {
    const auto& vec_ref = to_ref(vec);

    return (vec_ref.array() < vec_ref.coeff(s)).template cast<int>().sum();
  });
}

}  // namespace math
}  // namespace stan

#endif
