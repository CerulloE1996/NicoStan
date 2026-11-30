#ifndef STAN_MATH_PRIM_FUN_ZEROS_INT_ARRAY_HPP
#define STAN_MATH_PRIM_FUN_ZEROS_INT_ARRAY_HPP

#include <stan/math/prim/err.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstddef>
namespace nico {
namespace chunked_var {

//// (n repeated integers filled into thread storage once and returned by const reference)
inline const std::vector<int>& integers_repeated(const int value,
                                                 const std::size_t n);

}  // namespace chunked_var
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Return an integer array of zeros.
 *
 * @param K size of the array
 * @return an integer array of size K with all elements initialized to 0.
 * @throw std::domain_error if K is negative.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
inline const std::vector<int>& zeros_int_array(int K) {
  check_nonnegative(
      "zeros_int_array",
      "size",
      K);
  return ::nico::chunked_var::integers_repeated(
      0,
      static_cast<std::size_t>(K));
}
#else
inline std::vector<int> zeros_int_array(int K) {
  check_nonnegative("zeros_int_array", "size", K);
  return std::vector<int>(K, 0);
}
#endif

}  // namespace math
}  // namespace stan

#endif
