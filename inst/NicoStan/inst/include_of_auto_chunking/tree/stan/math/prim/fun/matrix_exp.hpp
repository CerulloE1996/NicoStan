#ifndef STAN_MATH_PRIM_FUN_MATRIX_EXP_HPP
#define STAN_MATH_PRIM_FUN_MATRIX_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/matrix_exp_pade.hpp>
#include <stan/math/prim/fun/matrix_exp_2x2.hpp>
#include <stan/math/prim/fun/square.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_ref.hpp>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the matrix exponential of the input
 * matrix.
 *
 * @tparam T type of the matrix
 * @param[in] A_in Matrix to exponentiate.
 * @return Matrix exponential, dynamically-sized.
 * @throw <code>std::invalid_argument</code> if the input matrix
 * is not square.
 */
template <typename T, typename = require_eigen_t<T>>
inline plain_type_t<T> matrix_exp(const T& A_in) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> plain_type_t<T> {
  //// (no chunked route takes a K x K matrix_exp yet: Stan's own whole Pade body never runs above min(50, chunk_size)
  ////  elements during an evaluation (recipe, "No fallback"); the stop fires only while a tape is open, outside a chunk)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_exp", static_cast<long>(A_in.size()));
#endif
  using std::exp;
#ifdef NICOSTAN_AUTO_CHUNKING
  const auto& A = to_ref(A_in);
#else
  const auto& A = A_in.eval();
#endif
  check_square("matrix_exp", "input matrix", A);
  if (T::RowsAtCompileTime == 1 && T::ColsAtCompileTime == 1) {
    plain_type_t<T> res;
    res << exp(A(0));
    return res;
  }
  if (A_in.size() == 0) {
    return {};
  }
  return (A.cols() == 2
          && square(value_of(A(0, 0)) - value_of(A(1, 1)))
                     + 4 * value_of(A(0, 1)) * value_of(A(1, 0))
                 > 0)
             ? matrix_exp_2x2(A)
             : matrix_exp_pade(A);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A_in)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp>(A_in)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp, false>(
          [](const auto&... nico_a) { return matrix_exp(nico_a...); }, A_in);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A_in)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_exp(nico_a...); }(A_in));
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
