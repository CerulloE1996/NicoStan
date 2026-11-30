#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Returns the solution of the system Ax=b.
 *
 * @tparam T1 type of the first matrix
 * @tparam T2 type of the right-hand side matrix or vector
 *
 * @param A Matrix.
 * @param b Right hand side matrix or vector.
 * @return x = A^-1 b, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <typename T1, typename T2,
          require_all_eigen_vt<std::is_arithmetic, T1, T2>* = nullptr>
inline Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime,
                     T2::ColsAtCompileTime>
mdivide_left(const T1& A, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: numbers only, no chunked route: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements whilst an evaluation's tape is open outside a chunk)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime, T2::ColsAtCompileTime> {
#endif
  check_square("mdivide_left", "A", A);
  check_multiplicable("mdivide_left", "A", A, "b", b);
  if (A.size() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  using ret_t = return_type_t<T1, T2>;
  using mat_a_t = Eigen::Matrix<ret_t, T1::RowsAtCompileTime, T1::ColsAtCompileTime>;
  Eigen::PartialPivLU<mat_a_t> lu(
      [&]() -> decltype(auto) {
        if constexpr (std::is_same<value_type_t<T1>, ret_t>::value) {
          return to_ref(A);
        } else {
          return mat_a_t(A);
        }
      }());
  if constexpr (std::is_same<value_type_t<T2>, ret_t>::value) {
    return lu.solve(to_ref(b));
  } else {
    return lu.solve(
        Eigen::Matrix<ret_t, T2::RowsAtCompileTime, T2::ColsAtCompileTime>(b));
  }
#else

  return Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime,
                       T1::ColsAtCompileTime>(A)
      .lu()
      .solve(Eigen::Matrix<return_type_t<T1, T2>, T2::RowsAtCompileTime,
                           T2::ColsAtCompileTime>(b));
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left, false>(
          [](const auto&... nico_a) { return mdivide_left(nico_a...); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left(nico_a...); }(A, b));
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
