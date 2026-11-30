#ifndef STAN_MATH_PRIM_FUN_LINSPACED_ROW_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_LINSPACED_ROW_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return a row vector of linearly spaced elements.
 *
 * This produces a row vector from low to high (inclusive) with elements spaced
 * as (high - low) / (K - 1). For K=1, the vector will contain the high value;
 * for K=0 it returns an empty vector.
 *
 * @param K size of the row vector
 * @param low smallest value
 * @param high largest value
 * @return A row vector of size K with elements linearly spaced between
 * low and high.
 * @throw std::domain_error if K is negative, if low is nan or infinite,
 * if high is nan or infinite, or if high is less than low.
 */
inline auto linspaced_row_vector(int K, double low, double high) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  static constexpr const char* function = "linspaced_row_vector";
  check_nonnegative(function, "size", K);
  check_finite(function, "low", low);
  check_finite(function, "high", high);
  check_greater_or_equal(function, "high", high, low);

  return Eigen::Matrix<double, 1, -1>::LinSpaced(K, low, high);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (!::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K), decltype(low), decltype(high)>::value) {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  } else {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_linspaced_row_vector>(K, low, high)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_linspaced_row_vector, false>(
          [](const auto&... nico_a) { return linspaced_row_vector(nico_a...); }, K, low, high);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K), decltype(low), decltype(high)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return linspaced_row_vector(nico_a...); }(K, low, high));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
