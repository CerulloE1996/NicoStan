#ifndef STAN_MATH_PRIM_FUN_MINUS_HPP
#define STAN_MATH_PRIM_FUN_MINUS_HPP

#include <NicoStan/auto_chunking_in_var/hooks.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/apply_vector_unary.hpp>

namespace stan {
namespace math {

#ifdef NICOSTAN_AUTO_CHUNKING
#ifndef NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_MINUS
#define NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_MINUS
template <typename... NicoArgs>
inline auto nico_unhooked_minus(const NicoArgs&... args) -> decltype(minus(args...)) {
  return minus(args...);
}
#endif
#endif

/**
 * Returns the negation of the specified scalar or matrix.
 *
 * @tparam T Type of subtrahend.
 * @param x Subtrahend.
 * @return Negation of subtrahend.
 */
template <typename T, require_not_std_vector_t<T>* = nullptr>
inline auto minus(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::hook<::nico::chunked_var::tag_minus, decltype(x)>::takes_over) {
    if (::nico::chunked_var::hook<::nico::chunked_var::tag_minus, decltype(x)>::takes_over_now(x)) {
      return ::nico::chunked_var::hook<::nico::chunked_var::tag_minus, decltype(x)>::apply(x);
    }
    return ::nico::chunked_var::hook<::nico::chunked_var::tag_minus, decltype(x)>::stans_own(x);
  } else {
#endif
  return -x;
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T, require_not_std_vector_t<T>* = nullptr>
inline auto nico_unhooked_minus(const T& x) {
  return -x;
}
#endif

/**
 * Return the negation of the each element of a vector
 *
 * @tparam T Type of container.
 * @param x Container.
 * @return Container where each element is negated.
 */
template <typename T>
inline auto minus(const std::vector<T>& x) {
  return apply_vector_unary<std::vector<T>>::apply(
      x, [](const auto& v) { return -v; });
}

}  // namespace math
}  // namespace stan

#endif
