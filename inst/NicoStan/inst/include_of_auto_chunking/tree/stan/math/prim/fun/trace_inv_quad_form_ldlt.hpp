#ifndef STAN_MATH_PRIM_FUN_TRACE_INV_QUAD_FORM_LDLT_HPP
#define STAN_MATH_PRIM_FUN_TRACE_INV_QUAD_FORM_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_inv_quad_form_ldlt_declared.hpp>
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
 *       trace(B^T A^-1 B)
 * where the LDLT_factor of A is provided.
 *
 * @tparam T type of the first matrix and the LDLT_factor
 * @tparam EigMat2 type of the second matrix
 * @param A first matrix as LDLT
 * @param B second matrix
 */
template <typename T, typename EigMat2,
          typename = require_all_not_st_var<T, EigMat2>>
inline return_type_t<T, EigMat2> trace_inv_quad_form_ldlt(LDLT_factor<T>& A,
                                                          const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: numbers only, Stan's own body block by block of B's columns through the factor held once,
  ////  functions/trace_inv_quad_form_ldlt.hpp; fvar operands, never made by a reverse evaluation, reach the stop)
  if constexpr (std::is_arithmetic<scalar_type_t<T>>::value && std::is_arithmetic<scalar_type_t<EigMat2>>::value) {
    if (::nico::chunked_functions::trace_inv_quad_form_ldlt_runs_by_chunks(A, B)) {
      return ::nico::chunked_functions::trace_inv_quad_form_ldlt_by_chunks<return_type_t<T, EigMat2>>(A, B);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T, EigMat2> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_inv_quad_form_ldlt",
                                                                static_cast<long>(A.matrix().size() + B.size()));
#endif

  check_multiplicable("trace_inv_quad_form_ldlt", "A", A.matrix(), "B", B);

  if (A.matrix().size() == 0) {
    return 0;
  }

  return B.cwiseProduct(mdivide_left_ldlt(A, B)).sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (stan::is_plain_type<std::decay_t<EigMat2>>::value && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_inv_quad_form_ldlt>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_inv_quad_form_ldlt, false>(
          [](const auto&... nico_a) { return trace_inv_quad_form_ldlt(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_inv_quad_form_ldlt(nico_a...); }(A, B));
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
