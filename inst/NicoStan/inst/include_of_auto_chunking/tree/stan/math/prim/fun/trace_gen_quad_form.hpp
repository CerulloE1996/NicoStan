#ifndef STAN_MATH_PRIM_FUN_TRACE_GEN_QUAD_FORM_HPP
#define STAN_MATH_PRIM_FUN_TRACE_GEN_QUAD_FORM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_quad_form_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/trace.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <exception>

namespace stan {
namespace math {

/**
 * Return the trace of D times the quadratic form of B and A.
 * That is, `trace_gen_quad_form(D, A, B) = trace(D * B' * A * B).`
 *
 * @tparam TD type of the first matrix or expression
 * @tparam TA type of the second matrix or expression
 * @tparam TB type of the third matrix or expression
 *
 * @param D multiplier
 * @param A outside term in quadratic form
 * @param B inner term in quadratic form
 * @return trace(D * B' * A * B)
 * @throw std::domain_error if A or D is not square
 * @throw std::domain_error if A cannot be multiplied by B or B cannot
 * be multiplied by D.
 */
template <typename TD, typename TA, typename TB,
          typename = require_all_eigen_t<TD, TA, TB>,
          typename = require_all_not_vt_var<TD, TA, TB>,
          typename = require_any_not_vt_arithmetic<TD, TA, TB>>
inline auto trace_gen_quad_form(const TD& D, const TA& A, const TB& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (agent 102, 25 Nov: this overload takes forward-mode (fvar) operands, which a reverse evaluation never
  ////  makes; no chunked route takes it, so Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_gen_quad_form",
                                                                static_cast<long>(D.size() + A.size() + B.size()));
#endif

  check_square("trace_gen_quad_form", "A", A);
  check_square("trace_gen_quad_form", "D", D);
  check_multiplicable("trace_gen_quad_form", "A", A, "B", B);
  check_multiplicable("trace_gen_quad_form", "B", B, "D", D);
  const auto& B_ref = to_ref(B);
  return multiply(B_ref, D.transpose()).cwiseProduct(multiply(A, B_ref)).sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(D), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form>(D, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form, false>(
          [](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }, D, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(D), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }(D, A, B));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the trace of D times the quadratic form of B and A.
 * That is, `trace_gen_quad_form(D, A, B) = trace(D * B' * A * B).`
 * This is the overload for arithmetic types to allow Eigen's expression
 * templates to be used for efficiency.
 *
 * @tparam EigMatD type of the first matrix or expression
 * @tparam EigMatA type of the second matrix or expression
 * @tparam EigMatB type of the third matrix or expression
 *
 * @param D multiplier
 * @param A outside term in quadratic form
 * @param B inner term in quadratic form
 * @return trace(D * B' * A * B)
 * @throw std::domain_error if A or D is not square
 * @throw std::domain_error if A cannot be multiplied by B or B cannot
 * be multiplied by D.
 */
template <typename EigMatD, typename EigMatA, typename EigMatB,
          require_all_eigen_vt<std::is_arithmetic, EigMatD, EigMatA,
                               EigMatB>* = nullptr>
inline double trace_gen_quad_form(const EigMatD& D, const EigMatA& A,
                                  const EigMatB& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own (B D^T).cwiseProduct(A B).sum() block by block of the M columns,
  ////  functions/trace_gen_quad_form.hpp)
  if (::nico::chunked_functions::trace_gen_quad_form_runs_by_chunks(D, A, B)) {
    return ::nico::chunked_functions::trace_gen_quad_form_by_chunks<double, true>(D, A, B);
  }
  auto nico_body_of_the_call = [&]() -> double {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_gen_quad_form",
                                                                static_cast<long>(D.size() + A.size() + B.size()));
#endif

  check_square("trace_gen_quad_form", "A", A);
  check_square("trace_gen_quad_form", "D", D);
  check_multiplicable("trace_gen_quad_form", "A", A, "B", B);
  check_multiplicable("trace_gen_quad_form", "B", B, "D", D);
  const auto& B_ref = to_ref(B);
  return (B_ref * D.transpose()).cwiseProduct(A * B_ref).sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(D), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form>(D, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form, false>(
          [](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }, D, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(D), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }(D, A, B));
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
