#ifndef STAN_MATH_PRIM_FUN_TGAMMA_HPP
#define STAN_MATH_PRIM_FUN_TGAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct tgamma_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/is_nonpositive_integer.hpp>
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
 * Return the gamma function applied to the specified argument.
 *
 * @param x Argument.
 * @return The gamma function applied to argument.
 */
inline double tgamma(double x) {
  if (x == 0.0 || is_nonpositive_integer(x)) {
    throw_domain_error("tgamma", "x", x, "x == 0 or negative integer");
  }
  return std::tgamma(x);
}

/**
 * Structure to wrap tgamma() so that it can be vectorized.
 *
 * @tparam T type of variable
 * @param x variable
 * @return Gamma function applied to x.
 * @throw std::domain_error if x is 0 or a negative integer
 */
struct tgamma_fun {
  template <typename T>
  static inline auto fun(const T& x) {
    return tgamma(x);
  }
};

/**
 * Vectorized version of tgamma().
 *
 * @tparam T type of container
 * @param x container
 * @return Gamma function applied to each value in x.
 * @throw std::domain_error if any value is 0 or a negative integer
 */
template <
    typename T,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T>* = nullptr,
    require_not_var_matrix_t<T>* = nullptr>
inline auto tgamma(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own tgamma chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/tgamma.hpp)
  if constexpr (stan::is_eigen_col_vector<T>::value && is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::tgamma_run_by_chunks>(x);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (#2, 25 Nov, #3's QC 22:2x: no chunked route took the call, so Stan's whole body never runs on more than
    ////  min(50, chunk_size) elements during an evaluation; the stop fires only here, where stock's body would run)
    if constexpr (!stan::is_stan_scalar<T>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("tgamma", static_cast<long>(x.size()));
    }
#endif
  return apply_scalar_unary<tgamma_fun, T>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tgamma>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tgamma, false>(
          [](const auto&... nico_a) { return tgamma(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return tgamma(nico_a...); }(x));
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
