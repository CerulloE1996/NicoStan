#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_LDLT_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_ref.hpp>
#include <type_traits>
#endif
#include <type_traits>

namespace stan {
namespace math {

/**
 * Returns the solution of the system Ax=b given an LDLT_factor of A
 *
 * @tparam T type of matrix in the LDLT_factor
 * @tparam EigMat type of the right hand side
 *
 * @param A LDLT_factor
 * @param b Right hand side matrix or vector.
 * @return x = A^-1 b, solution of the linear system.
 * @throws std::domain_error if rows of b don't match the size of A.
 */
template <typename T, typename EigMat, require_eigen_t<EigMat>* = nullptr,
          require_all_not_st_var<T, EigMat>* = nullptr,
          require_any_not_t<std::is_arithmetic<value_type_t<T>>,
                            is_fvar<value_type_t<EigMat>>>* = nullptr>
inline Eigen::Matrix<return_type_t<T, EigMat>, -1,
                     EigMat::ColsAtCompileTime>
mdivide_left_ldlt(LDLT_factor<T>& A, const EigMat& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: numbers or fvars, no chunked route: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements whilst an evaluation's tape is open outside a chunk)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_ldlt", static_cast<long>(A.matrix().size() > b.size() ? A.matrix().size() : b.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T, EigMat>, -1, EigMat::ColsAtCompileTime> {
#endif

  check_multiplicable("mdivide_left_ldlt", "A", A.matrix(), "b", b);

  if (A.matrix().cols() == 0) {
    return {0, b.cols()};
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  using ret_t = return_type_t<T, EigMat>;
  if constexpr (std::is_same<value_type_t<EigMat>, ret_t>::value) {
    return A.ldlt().solve(to_ref(b));
  } else {
    return A.ldlt().solve(
        Eigen::Matrix<ret_t, EigMat::RowsAtCompileTime, EigMat::ColsAtCompileTime>(b));
  }
#else
  return A.ldlt().solve(
      Eigen::Matrix<return_type_t<T, EigMat>, EigMat::RowsAtCompileTime,
                    EigMat::ColsAtCompileTime>(b));
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (stan::is_plain_type<std::decay_t<EigMat>>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_ldlt>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_ldlt, false>(
          [](auto& nico_a0, const auto& nico_a1) { return mdivide_left_ldlt(nico_a0, nico_a1); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](auto& nico_a0, const auto& nico_a1) { return mdivide_left_ldlt(nico_a0, nico_a1); }(A, b));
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
