#ifndef STAN_MATH_PRIM_FUN_MATRIX_EXP_MULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_MATRIX_EXP_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/matrix_exp_action_handler.hpp>

namespace stan {
namespace math {

/**
 * Return product of exp(A) and B, where A is a NxN double matrix,
 * B is a NxCb double matrix, and t is a double
 *
 * @tparam Cb number of columns in matrix B, can be -1
 * @param[in] A Matrix
 * @param[in] B Matrix
 * @return exponential of A multiplies B
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_all_st_same<double, EigMat1, EigMat2>* = nullptr>
inline Eigen::Matrix<double, -1, EigMat2::ColsAtCompileTime>
matrix_exp_multiply(const EigMat1& A, const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: numbers only; no chunked route takes matrix_exp_action_handler().action(A, B) yet (its
  ////  K x Cb working matrices are whole): Stan's own whole body never runs above min(50, chunk_size) elements
  ////  whilst an evaluation runs)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "matrix_exp_multiply", static_cast<long>(A.size() > B.size() ? A.size() : B.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, EigMat2::ColsAtCompileTime> {
#endif

  check_square("matrix_exp_multiply", "input matrix", A);
  check_multiplicable("matrix_exp_multiply", "A", A, "B", B);
  if (A.size() == 0) {
    return {0, B.cols()};
  }

  return matrix_exp_action_handler().action(A, B);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp_multiply>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp_multiply, false>(
          [](const auto&... nico_a) { return matrix_exp_multiply(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_exp_multiply(nico_a...); }(A, B));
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
