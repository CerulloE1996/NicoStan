#ifndef STAN_MATH_PRIM_FUN_SIZE_HPP
#define STAN_MATH_PRIM_FUN_SIZE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <cstdint>
#include <vector>

namespace stan {
namespace math {

/** \ingroup type_trait
 * Returns the length of primitive scalar types
 * that are always of length 1.
 */
template <typename T, require_stan_scalar_t<T>* = nullptr>
inline int64_t size(const T& /*x*/) {
  return 1;
}

/** \ingroup type_trait
 * Returns the size of the provided Eigen matrix, expression or std::vector.
 *
 * @param m input  \c Eigen \c Matrix, expression or std::vector
 * @tparam T type of m
 */
template <typename T, require_container_t<T>* = nullptr>
inline int64_t size(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int64_t {
#endif

  return m.size();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_size>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_size, false>(
          [](const auto&... nico_a) { return size(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return size(nico_a...); }(m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T, require_var_matrix_t<T>* = nullptr>
inline int64_t size(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int64_t {
#endif

  return m.size();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_size>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_size, false>(
          [](const auto&... nico_a) { return size(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return size(nico_a...); }(m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
