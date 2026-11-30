#ifndef STAN_MATH_PRIM_FUN_DETERMINANT_HPP
#define STAN_MATH_PRIM_FUN_DETERMINANT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Returns the determinant of the specified square matrix.
 *
 * @tparam T type of the matrix (must be derived from \c Eigen::MatrixBase)
 *
 * @param m Specified matrix.
 * @return Determinant of the matrix.
 * @throw std::domain_error if matrix is not square.
 */
template <typename T, require_eigen_vt<std::is_arithmetic, T>* = nullptr>
inline value_type_t<T> determinant(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> value_type_t<T> {
  //// (cut SB6 (4): a matrix of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("determinant", static_cast<long>(m.size()));
#endif

  check_square("determinant", "m", m);
  return m.determinant();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_determinant>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_determinant, false>(
          [](const auto&... nico_a) { return determinant(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return determinant(nico_a...); }(m));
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
