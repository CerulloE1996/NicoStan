#ifndef STAN_MATH_PRIM_FUN_TRACE_QUAD_FORM_HPP
#define STAN_MATH_PRIM_FUN_TRACE_QUAD_FORM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_quad_form_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace stan {
namespace math {

/**
 * Compute trace(B^T A B).
 *
 * @tparam EigMat1 type of the first matrix
 * @tparam EigMat2 type of the second matrix
 *
 * @param A matrix
 * @param B matrix
 * @return The trace of B^T A B
 * @throw std::domain_error if A is not square
 * @throw std::domain_error if A cannot be multiplied by B
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_vt<std::is_arithmetic, EigMat1, EigMat2>* = nullptr>
inline return_type_t<EigMat1, EigMat2> trace_quad_form(const EigMat1& A,
                                                       const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of B's columns, functions/trace_quad_form.hpp)
  if (::nico::chunked_functions::trace_quad_form_runs_by_chunks(A, B)) {
    return ::nico::chunked_functions::trace_quad_form_by_chunks<return_type_t<EigMat1, EigMat2>>(A, B);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<EigMat1, EigMat2> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_quad_form",
                                                                static_cast<long>(A.size() + B.size()));
#endif

  check_square("trace_quad_form", "A", A);
  check_multiplicable("trace_quad_form", "A", A, "B", B);
  const auto& B_ref = to_ref(B);
  return B_ref.cwiseProduct(A * B_ref).sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_quad_form>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_quad_form, false>(
          [](const auto&... nico_a) { return trace_quad_form(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_quad_form(nico_a...); }(A, B));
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
