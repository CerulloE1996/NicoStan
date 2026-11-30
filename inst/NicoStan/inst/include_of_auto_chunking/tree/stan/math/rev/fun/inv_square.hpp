#ifndef STAN_MATH_REV_FUN_INV_SQUARE_HPP
#define STAN_MATH_REV_FUN_INV_SQUARE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/inv_square.hpp>

namespace stan {
namespace math {

/**
 *
   \f[
   \mbox{inv\_square}(x) =
   \begin{cases}
     \frac{1}{x^2} & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{inv\_square}(x)}{\partial x} =
   \begin{cases}
     -\frac{2}{x^3} & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 */
inline var inv_square(const var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_inv_square>(a);
  }
  auto* const avi = a.vi_.plain();
  const double av = avi->val_;
  //// (Stan's own maths of the #else branch below, term for term: a_cube, inv_square(a), adj -= 2 * adj / a_cube;
  ////  agent 043, 25 Nov, in place of 1/a * 1/a and a stored -2 / a^3, which round differently from stock)
  const double a_cube = av * av * av;
  return make_callback_var(inv_square(av), [avi, a_cube](auto& vi) noexcept {
    avi->adj_ -= 2 * vi.adj_ / a_cube;
  });
#else
  auto a_cube = a.val() * a.val() * a.val();
  return make_callback_var(inv_square(a.val()), [a, a_cube](auto& vi) mutable {
    a.adj() -= 2 * vi.adj() / a_cube;
  });
#endif
}

}  // namespace math
}  // namespace stan
#endif
