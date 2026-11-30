#ifndef STAN_MATH_PRIM_FUN_SQUARED_DISTANCE_HPP
#define STAN_MATH_PRIM_FUN_SQUARED_DISTANCE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/square.hpp>

namespace stan {
namespace math {

/**
 * Returns the squared distance.
 *
 * @tparam Scal1 Type of the first scalar.
 * @tparam Scal2 Type of the second scalar.
 * @param x1 First scalar.
 * @param x2 Second scalar.
 * @return Squared distance between scalars
 * @throw std::domain_error Any scalar is not finite.
 */
template <typename Scal1, typename Scal2,
          require_all_stan_scalar_t<Scal1, Scal2>* = nullptr,
          require_all_not_var_t<Scal1, Scal2>* = nullptr>
inline return_type_t<Scal1, Scal2> squared_distance(const Scal1& x1,
                                                    const Scal2& x2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<Scal1, Scal2> {
#endif

  check_finite("squared_distance", "x1", x1);
  check_finite("squared_distance", "x2", x2);
  return square(x1 - x2);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance>(x1, x2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance, false>(
          [](const auto&... nico_a) { return squared_distance(nico_a...); }, x1, x2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return squared_distance(nico_a...); }(x1, x2));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the squared distance between the specified vectors
 * of the same dimensions.
 *
 * @tparam EigVec1 type of the first vector (must be derived from \c
 * Eigen::MatrixBase and have one compile time dimension equal to 1)
 * @tparam EigVec2 type of the second vector (must be derived from \c
 * Eigen::MatrixBase and have one compile time dimension equal to 1)
 * @param v1 First vector.
 * @param v2 Second vector.
 * @return Square of distance between vectors.
 * @throw std::domain_error If the vectors are not the same
 * size.
 */
template <typename EigVec1, typename EigVec2,
          require_all_eigen_vector_t<EigVec1, EigVec2>* = nullptr,
          require_all_not_eigen_vt<is_var, EigVec1, EigVec2>* = nullptr>
inline return_type_t<EigVec1, EigVec2> squared_distance(const EigVec1& v1,
                                                        const EigVec2& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<EigVec1, EigVec2> {
#endif

  check_matching_sizes("squared_distance", "v1", v1, "v2", v2);
  return (as_column_vector_or_scalar(v1) - as_column_vector_or_scalar(v2))
      .squaredNorm();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_squared_distance, false>(
          [](const auto&... nico_a) { return squared_distance(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return squared_distance(nico_a...); }(v1, v2));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(v1)>, std::decay_t<decltype(v2)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("squared_distance", std::max(::nico::chunked_functions::elements_of_an_operand(v1), ::nico::chunked_functions::elements_of_an_operand(v2)));
      }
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
