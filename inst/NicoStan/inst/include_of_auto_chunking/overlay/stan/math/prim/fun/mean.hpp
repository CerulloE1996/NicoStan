#ifndef STAN_MATH_PRIM_FUN_MEAN_HPP
#define STAN_MATH_PRIM_FUN_MEAN_HPP
#include <NicoStan/auto_chunking_in_var/hooks.hpp>

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/functor/apply_vector_unary.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the sample mean (i.e., average) of the coefficients
 * in the specified std vector, vector, row vector, or matrix.
 *
 * @tparam T type of the matrix
 *
 * @param m Specified std vector, vector, row vector, or matrix.
 * @return Sample mean of container coefficients.
 */

#ifdef NICOSTAN_AUTO_CHUNKING
#ifndef NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_MEAN
#define NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_MEAN
template <typename... NicoArgs>
inline auto nico_unhooked_mean(const NicoArgs&... args) -> decltype(mean(args...)) {
  return mean(args...);
}
#endif
#endif
template <typename T, require_container_t<T>* = nullptr>
inline return_type_t<T> mean(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::hook<::nico::chunked_var::tag_mean, decltype(m)>::takes_over) {
    if (::nico::chunked_var::hook<::nico::chunked_var::tag_mean, decltype(m)>::takes_over_now(m)) {
      return ::nico::chunked_var::hook<::nico::chunked_var::tag_mean, decltype(m)>::apply(m);
    }
  }
  {
#endif

  check_nonzero_size("mean", "m", m);
  return apply_vector_unary<T>::reduce(m,
                                       [](const auto& a) { return a.mean(); });

#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T, require_container_t<T>* = nullptr>
inline return_type_t<T> nico_unhooked_mean(const T& m) {
  check_nonzero_size("mean", "m", m);
  return apply_vector_unary<T>::reduce(m,
                                       [](const auto& a) { return a.mean(); });
}
#endif


}  // namespace math
}  // namespace stan

#endif
