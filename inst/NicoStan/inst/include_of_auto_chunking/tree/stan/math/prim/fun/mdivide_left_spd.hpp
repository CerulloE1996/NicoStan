#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_SPD_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_SPD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace stan {
namespace math {

/**
 * Returns the solution of the system Ax=b where A is symmetric positive
 * definite.
 *
 * @tparam EigMat1 type of the first matrix
 * @tparam EigMat2 type of the right-hand side matrix or vector
 *
 * @param A Matrix.
 * @param b Right hand side matrix or vector.
 * @return x = A^-1 b, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_all_not_vt_var<EigMat1, EigMat2>* = nullptr>
inline Eigen::Matrix<return_type_t<EigMat1, EigMat2>,
                     EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime>
mdivide_left_spd(const EigMat1& A, const EigMat2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: numbers or fvars, no chunked route: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements whilst an evaluation's tape is open outside a chunk)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_spd", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<EigMat1, EigMat2>, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
#endif
  static constexpr const char* function = "mdivide_left_spd";
  check_multiplicable(function, "A", A, "b", b);
  const auto& A_ref = to_ref(A);
  check_symmetric(function, "A", A_ref);
  check_not_nan(function, "A", A_ref);
  if (A.size() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  using ret_t = return_type_t<EigMat1, EigMat2>;
  using mat_a_t
      = Eigen::Matrix<ret_t, EigMat1::RowsAtCompileTime, EigMat1::ColsAtCompileTime>;
  Eigen::LLT<mat_a_t> llt(
      [&]() -> decltype(auto) {
        if constexpr (std::is_same<value_type_t<EigMat1>, ret_t>::value) {
          return (A_ref);
        } else {
          return mat_a_t(A_ref);
        }
      }());
  check_pos_definite(function, "A", llt);
  if constexpr (std::is_same<value_type_t<EigMat2>, ret_t>::value) {
    return llt.solve(to_ref(b));
  } else {
    return llt.solve(
        Eigen::Matrix<ret_t, EigMat2::RowsAtCompileTime, EigMat2::ColsAtCompileTime>(b));
  }
#else

  auto llt
      = Eigen::Matrix<return_type_t<EigMat1, EigMat2>,
                      EigMat1::RowsAtCompileTime, EigMat1::ColsAtCompileTime>(
            A_ref)
            .llt();
  check_pos_definite(function, "A", llt);
  return llt.solve(
      Eigen::Matrix<return_type_t<EigMat1, EigMat2>, EigMat2::RowsAtCompileTime,
                    EigMat2::ColsAtCompileTime>(b));
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd, false>(
          [](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }(A, b));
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
