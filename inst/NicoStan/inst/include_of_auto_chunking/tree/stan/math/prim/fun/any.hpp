#ifndef STAN_MATH_PRIM_FUN_ANY_HPP
#define STAN_MATH_PRIM_FUN_ANY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/for_each.hpp>
#include <algorithm>

namespace stan {
namespace math {

/**
 * Return true if any values in the input are true.
 *
 * Overload for a single boolean input
 *
 * @tparam T Any type convertible to `bool`
 * @param x boolean input
 * @return The input unchanged
 */
template <typename T, require_t<std::is_convertible<T, bool>>* = nullptr>
constexpr inline bool any(T x) {
  return x;
}

/**
 * Return true if any values in the input are true.
 *
 * Overload for Eigen types
 *
 * @tparam ContainerT A type derived from `Eigen::EigenBase` that has an
 *                      `integral` scalar type
 * @param x Eigen object of boolean inputs
 * @return Boolean indicating whether any elements are true
 */
template <typename ContainerT,
          require_eigen_st<std::is_integral, ContainerT>* = nullptr>
inline bool any(const ContainerT& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> bool {
  //// (cut SB6 (4): Stan's own whole body never runs above min(50, chunk_size) elements, counted in total)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("any", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return x.any();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_any>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_any, false>(
          [](const auto&... nico_a) { return any(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return any(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// Forward-declaration for correct resolution of any(std::vector<std::tuple>)
template <typename... Types>
inline bool any(const std::tuple<Types...>& x);

/**
 * Return true if any values in the input are true.
 *
 * Overload for a std::vector/nested inputs. The Eigen::Map/apply_vector_unary
 * approach cannot be used as std::vector<bool> types do not have a .data()
 * member and are not always stored contiguously.
 *
 * @tparam InnerT Type within std::vector
 * @param x Nested container of boolean inputs
 * @return Boolean indicating whether any elements are true
 */
template <typename InnerT>
inline bool any(const std::vector<InnerT>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> bool {
  //// (cut SB6 (4): Stan's own whole body never runs above min(50, chunk_size) elements, counted in total)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("any", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return std::any_of(x.begin(), x.end(), [](const auto& i) { return any(i); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_any>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_any, false>(
          [](const auto&... nico_a) { return any(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return any(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return true if any values in the input are true.
 *
 * Overload for a tuple input.
 *
 * @tparam Types of items within tuple
 * @param x Tuple of boolean scalar-type elements
 * @return Boolean indicating whether any elements are true
 */
template <typename... Types>
inline bool any(const std::tuple<Types...>& x) {
  bool any_true = false;
  math::for_each(
      [&any_true](const auto& i) {
        any_true = any_true || any(i);
        return;
      },
      x);
  return any_true;
}

}  // namespace math
}  // namespace stan

#endif
