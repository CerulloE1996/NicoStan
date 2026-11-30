#ifndef STAN_MATH_PRIM_FUN_EXP2_HPP
#define STAN_MATH_PRIM_FUN_EXP2_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct exp2_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * Structure to wrap `exp2()` so it can be vectorized.
 */
struct exp2_fun {
  /**
   * Return the base two exponent of the specified argument.
   *
   * @tparam T type of argument
   * @param x argument
   * @return Base two exponent of the argument.
   */
  template <typename T>
  static inline auto fun(const T& x) {
    using std::exp2;
    return exp2(x);
  }
};

/**
 * Return the elementwise `exp2()` of the specified argument,
 * which may be a scalar or any Stan container of numeric scalars.
 * The return type is the same as the argument type.
 *
 * @tparam T type of container
 * @param x container
 * @return Elementwise exp2 of members of container.
 */
template <
    typename T,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T>* = nullptr,
    require_not_var_matrix_t<T>* = nullptr>
inline auto exp2(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own exp2 chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/exp2.hpp)
  if constexpr (stan::is_eigen_col_vector<T>::value && is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      //// (the result is the handle elementwise_by_chunks returns, of type plain_type_t<T>: returned as it is, no copy)
      return ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::exp2_run_by_chunks>(x);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars;
  ////  the stop stood inside the lambda below, after the hand routes, and now stands in front of every route)
  if constexpr (is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("exp2", ::nico::chunked_functions::elements_of_an_operand(x));
  }
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_unary<exp2_fun, T>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp2>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp2, false>(
          [](const auto&... nico_a) { return exp2(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return exp2(nico_a...); }(x));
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
