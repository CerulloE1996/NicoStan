#ifndef STAN_MATH_PRIM_FUN_UNITSPACED_ARRAY_HPP
#define STAN_MATH_PRIM_FUN_UNITSPACED_ARRAY_HPP

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
namespace nico {
namespace chunked_var {

//// (K integers linearly spaced into thread storage once and returned by const reference)
inline const std::vector<int>& integers_linearly_spaced(const int K,
                                                        const int low,
                                                        const int high);

}  // namespace chunked_var
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Return an array of integers in an ordered sequence.
 *
 * This produces an array from low to high (included).
 *
 * @param low smallest integer
 * @param high largest integer
 * @return An array of size (high - low + 1) with elements linearly spaced
 * between low and high.
 * @throw std::domain_error if high is less than low.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
inline const std::vector<int>& unitspaced_array(int low,
                                                int high) {
  static constexpr const char* function = "unitspaced_array";
  check_greater_or_equal(
      function,
      "high",
      high,
      low);
  int K = std::abs(high - low + 1);
  return ::nico::chunked_var::integers_linearly_spaced(
      K,
      low,
      high);
}
#else
inline std::vector<int> unitspaced_array(int low, int high) {
  static constexpr const char* function = "unitspaced_array";
  check_greater_or_equal(function, "high", high, low);

  int K = std::abs(high - low + 1);
  std::vector<int> result(K);
  Eigen::Map<Eigen::Matrix<int, -1, 1>>(result.data(), K)
      = Eigen::Matrix<int, -1, 1>::LinSpaced(K, low, high);
  return result;
}
#endif

}  // namespace math
}  // namespace stan

#endif
