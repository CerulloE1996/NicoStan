#ifndef STAN_MATH_REV_FUN_FABS_HPP
#define STAN_MATH_REV_FUN_FABS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct fabs_of_a_var_matrix_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <cmath>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/fabs.hpp>

namespace stan {
namespace math {

/**
 * Return the absolute value of the variable (cmath).
 *
 * Choosing an arbitrary value at the non-differentiable point 0,
 *
 * \f$\frac{d}{dx}|x| = \mbox{sgn}(x)\f$.
 *
 * where \f$\mbox{sgn}(x)\f$ is the signum function, taking values
 * -1 if \f$x < 0\f$, 0 if \f$x == 0\f$, and 1 if \f$x == 1\f$.
 *
 * The function <code>abs()</code> provides the same behavior, with
 * <code>abs()</code> defined in stdlib.h and <code>fabs()</code>
 * defined in <code>cmath</code>.
 * The derivative is 0 if the input is 0.
 *
 * Returns std::numeric_limits<double>::quiet_NaN() for NaN inputs.
 *
 *
   \f[
   \mbox{fabs}(x) =
   \begin{cases}
     |x| & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{fabs}(x)}{\partial x} =
   \begin{cases}
     -1 & \mbox{if } x < 0 \\
     0 & \mbox{if } x = 0 \\
     1 & \mbox{if } x > 0 \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Input variable.
 * @return Absolute value of variable.
 */
inline var fabs(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<stan::math::var,
        ::nico::chunked_var::call::of_abs>(a);
  }
#endif
  if (a.val() > 0.0) {
    return a;
  } else if (a.val() < 0.0) {
    return -a;
  } else if (a.val() == 0) {
    return var(new vari(0));
  } else {
    return make_callback_var(NOT_A_NUMBER,
                             [a](auto& vi) mutable { a.adj() = NOT_A_NUMBER; });
  }
}

/**
 * Return the absolute value of the variable (cmath).
 *
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param a Input variable.
 * @return Absolute value of variable.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto fabs(const VarMat& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own fabs of this overload,
  ////  functions/fabs.hpp fabs_of_a_var_matrix_run_by_chunks, chunk by chunk at the calculator's chunk size through the
  ////  elementwise route (functions/elementwise_function_run_by_chunks.hpp), as rev/fun/logit.hpp does)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::fabs_of_a_var_matrix_run_by_chunks>(a);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("fabs", ::nico::chunked_functions::elements_of_an_operand(a));
#endif
  return make_callback_var(
      a.val().unaryExpr([](const auto x) {
        if (unlikely(is_nan(x))) {
          return NOT_A_NUMBER;
        } else {
          return std::abs(x);
        }
      }),
      [a](const auto& vi) mutable {
        for (Eigen::Index j = 0; j < vi.cols(); ++j) {
          for (Eigen::Index i = 0; i < vi.rows(); ++i) {
            const auto x = a.val().coeffRef(i, j);
            if (unlikely(is_nan(x))) {
              a.adj().coeffRef(i, j) = NOT_A_NUMBER;
            } else if (x < 0.0) {
              a.adj().coeffRef(i, j) -= vi.adj_.coeff(i, j);
            } else {
              a.adj().coeffRef(i, j) += vi.adj_.coeff(i, j);
            }
          }
        }
      });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_abs>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_abs, false>(
          [](const auto&... nico_a) { return fabs(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fabs(nico_a...); }(a));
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
