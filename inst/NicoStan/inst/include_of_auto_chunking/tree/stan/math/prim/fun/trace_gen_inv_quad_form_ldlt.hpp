#ifndef STAN_MATH_PRIM_FUN_TRACE_GEN_INV_QUAD_FORM_LDLT_HPP
#define STAN_MATH_PRIM_FUN_TRACE_GEN_INV_QUAD_FORM_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_inv_quad_form_ldlt_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <stan/math/prim/fun/trace.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/multiply.hpp>

namespace stan {
namespace math {

/**
 * Compute the trace of an inverse quadratic form.  I.E., this computes
 *       trace(D B^T A^-1 B)
 * where D is a square matrix and the LDLT_factor of A is provided.
 *
 * @tparam EigMat1 type of the first matrix
 * @tparam T2 type of matrix in the LDLT_factor
 * @tparam EigMat3 type of the third matrix
 *
 * @param D multiplier
 * @param A LDLT_factor
 * @param B inner term in quadratic form
 * @return trace(D * B^T * A^-1 * B)
 * @throw std::domain_error if D is not square
 * @throw std::domain_error if A cannot be multiplied by B or B cannot
 * be multiplied by D.
 */
template <typename EigMat1, typename T2, typename EigMat3,
          require_not_col_vector_t<EigMat1>* = nullptr,
          require_all_not_st_var<EigMat1, T2, EigMat3>* = nullptr>
inline return_type_t<EigMat1, T2, EigMat3> trace_gen_inv_quad_form_ldlt(
    const EigMat1& D, LDLT_factor<T2>& A, const EigMat3& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: numbers only, Stan's own body block by block of the M columns through the factor held once,
  ////  functions/trace_gen_inv_quad_form_ldlt.hpp; fvar operands, never made by a reverse evaluation, reach the stop)
  if constexpr (std::is_arithmetic<scalar_type_t<EigMat1>>::value && std::is_arithmetic<scalar_type_t<T2>>::value
                && std::is_arithmetic<scalar_type_t<EigMat3>>::value) {
    if (::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_runs_by_chunks(D, A, B)) {
      return ::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_by_chunks<return_type_t<EigMat1, T2, EigMat3>>(
          D, A, B);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<EigMat1, T2, EigMat3> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "trace_gen_inv_quad_form_ldlt", static_cast<long>(D.size() + A.matrix().size() + B.size()));
#endif

  check_square("trace_gen_inv_quad_form_ldlt", "D", D);
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "A", A.matrix(), "B", B);
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "B", B, "D", D);

  if (D.size() == 0 || A.matrix().size() == 0) {
    return 0;
  }

  return multiply(B, D.transpose()).cwiseProduct(mdivide_left_ldlt(A, B)).sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (stan::is_plain_type<std::decay_t<EigMat1>>::value && stan::is_plain_type<std::decay_t<EigMat3>>::value && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(D), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_inv_quad_form_ldlt>(D, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_inv_quad_form_ldlt, false>(
          [](const auto&... nico_a) { return trace_gen_inv_quad_form_ldlt(nico_a...); }, D, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(D), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_gen_inv_quad_form_ldlt(nico_a...); }(D, A, B));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Compute the trace of an inverse quadratic form.  I.E., this computes
 *       `trace(diag(D) B^T A^-1 B)`
 * where D is the diagonal of a diagonal matrix (`diag(D)` is the diagonal
 * matrix itself) and the LDLT_factor of A is provided.
 *
 * @tparam EigVec type of the diagonal of first matrix
 * @tparam T type of matrix in the LDLT_factor
 * @tparam EigMat type of the B matrix
 *
 * @param D diagonal of multiplier
 * @param A LDLT_factor
 * @param B inner term in quadratic form
 * @return trace(diag(D) * B^T * A^-1 * B)
 * @throw std::domain_error if A cannot be multiplied by B or B cannot
 * be multiplied by diag(D).
 */
template <typename EigVec, typename T, typename EigMat,
          require_col_vector_t<EigVec>* = nullptr,
          require_all_not_st_var<EigVec, T, EigMat>* = nullptr>
inline return_type_t<EigVec, T, EigMat> trace_gen_inv_quad_form_ldlt(
    const EigVec& D, LDLT_factor<T>& A, const EigMat& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: numbers only, Stan's own body block by block of the M columns through the factor held once,
  ////  functions/trace_gen_inv_quad_form_ldlt.hpp; fvar operands, never made by a reverse evaluation, reach the stop)
  if constexpr (std::is_arithmetic<scalar_type_t<EigVec>>::value && std::is_arithmetic<scalar_type_t<T>>::value
                && std::is_arithmetic<scalar_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_runs_by_chunks(D, A, B)) {
      return ::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_by_chunks<return_type_t<EigVec, T, EigMat>>(
          D, A, B);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<EigVec, T, EigMat> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "trace_gen_inv_quad_form_ldlt", static_cast<long>(D.size() + A.matrix().size() + B.size()));
#endif

  check_multiplicable("trace_gen_inv_quad_form_ldlt", "A", A.matrix(), "B", B);
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "B", B, "D", D);

  if (D.size() == 0 || A.matrix().size() == 0) {
    return 0;
  }

  return (B * D.asDiagonal()).cwiseProduct(mdivide_left_ldlt(A, B)).sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (stan::is_plain_type<std::decay_t<EigVec>>::value && stan::is_plain_type<std::decay_t<EigMat>>::value && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(D), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_inv_quad_form_ldlt>(D, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_inv_quad_form_ldlt, false>(
          [](const auto&... nico_a) { return trace_gen_inv_quad_form_ldlt(nico_a...); }, D, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(D), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_gen_inv_quad_form_ldlt(nico_a...); }(D, A, B));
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
