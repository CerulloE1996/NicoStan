#ifndef STAN_MATH_REV_FUN_COS_HPP
#define STAN_MATH_REV_FUN_COS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stdexcept>
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/cosh.hpp>
#include <stan/math/rev/fun/sinh.hpp>
#include <stan/math/prim/fun/cos.hpp>
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the cosine of a radian-scaled variable (cmath).
 *
 * The derivative is defined by
 *
 * \f$\frac{d}{dx} \cos x = - \sin x\f$.
 *
 *
   \f[
   \mbox{cos}(x) =
   \begin{cases}
     \cos(x) & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{cos}(x)}{\partial x} =
   \begin{cases}
     -\sin(x) & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Variable for radians of angle.
 * @return Cosine of variable.
 */
inline var cos(var a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_cos>(a, 0.0);
  }
#endif
  return make_callback_var(std::cos(a.val()), [a](const auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (vi.adj() == 0.0) {
      return;
    }
#endif
    a.adj() -= vi.adj() * std::sin(a.val());
  });
}

/**
 * Return the cosine of a radian-scaled variable (cmath).
 *
 *
 * @tparam Varmat a `var_value` with inner Eigen type
 * @param a Variable for radians of angle.
 * @return Cosine of variable.
 */
template <typename VarMat, require_var_matrix_t<VarMat>* = nullptr>
inline auto cos(const VarMat& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own cos and its partial -sin, chunk by chunk,
  ////  functions/cos.hpp through var_matrix_elementwise_by_chunks, its result and adjoints in the store of the
  ////  evaluation made once; agent 029, 25 Nov, as rev/fun/log.hpp)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
    return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
        ::nico::chunked_functions::cos_run_by_chunks>(a);
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole arena results
  ////  is gone (25 Nov); a column of vars runs by chunks through functions/cos.hpp; the copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a.size()))) {
    throw std::domain_error(
        "auto-chunking: cos of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif
  return make_callback_var(
      a.val().array().cos().matrix(), [a](const auto& vi) mutable {
        a.adj() -= vi.adj().cwiseProduct(a.val().array().sin().matrix());
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cos>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cos, false>(
          [](const auto&... nico_a) { return cos(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cos(nico_a...); }(a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cos", static_cast<long>(a.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cos", static_cast<long>(a.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}
/**
 * Return the cosine of the complex argument.
 *
 * @param[in] z argument
 * @return cosine of the argument
 */
inline std::complex<var> cos(const std::complex<var>& z) {
  return stan::math::internal::complex_cos(z);
}

}  // namespace math
}  // namespace stan
#endif
