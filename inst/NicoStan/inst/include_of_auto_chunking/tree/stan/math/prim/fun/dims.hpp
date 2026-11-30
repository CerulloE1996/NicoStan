#ifndef STAN_MATH_PRIM_FUN_DIMS_HPP
#define STAN_MATH_PRIM_FUN_DIMS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Pushes dimensions of given argument into given result vector.
 *
 * For a scalar that is a no-op.
 * @tparam type of scalar
 * @param x argument
 * @param result result
 */
template <typename T, require_stan_scalar_t<T>* = nullptr>
inline void dims(const T& x, std::vector<int>& result) {}

/**
 * Pushes dimensions of given argument into given result vector.
 *
 * For an Eigen type those are the numbers of rows and columns.
 * @param x argument
 * @param result result
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline void dims(const T& x, std::vector<int>& result) {
  result.push_back(x.rows());
  result.push_back(x.cols());
}

/**
 * Pushes dimensions of given argument into given result vector.
 *
 * For a `std::vector` that is its size and dimensions of its elements.
 * @tparam type of scalar
 * @tparam Alloc type of allocator
 * @param x argument
 * @param result result
 */
template <typename T, typename Alloc>
inline void dims(const std::vector<T, Alloc>& x, std::vector<int>& result) {
  result.push_back(x.size());
  if (x.size() > 0) {
    dims(x[0], result);
  }
}

/**
 * Determines dimensions of an argument.
 * @param x argument
 * @return vector of sizes in each of arguemnt's dimensions
 */
template <typename T>
inline std::vector<int> dims(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<int> {
#endif

  std::vector<int> result;
  dims(x, result);
  return result;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dims>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dims, false>(
          [](const auto&... nico_a) { return dims(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dims(nico_a...); }(x));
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
