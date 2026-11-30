#ifndef STAN_MATH_REV_FUN_FLOOR_HPP
#define STAN_MATH_REV_FUN_FLOOR_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_nan.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the floor of the specified variable (cmath).
 *
 * The derivative of the floor function is defined and
 * zero everywhere but at integers, so we set these derivatives
 * to zero for convenience,
 *
 * \f$\frac{d}{dx} {\lfloor x \rfloor} = 0\f$.
 *
 * The floor function rounds down.  For double values, this is the largest
 * integral value that is not greater than the specified value.
 * Although this function is not differentiable because it is
 * discontinuous at integral values, its gradient is returned as
 * zero everywhere.
 *
   \f[
   \mbox{floor}(x) =
   \begin{cases}
     \lfloor x \rfloor & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{floor}(x)}{\partial x} =
   \begin{cases}
     0 & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a Input variable.
 * @return Floor of the variable.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
inline stan::math::var floor(const stan::math::var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, 0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_floor>(a);
  }
#endif
  return stan::math::var(std::floor(a.val()));
}

#else
inline var floor(const var& a) { return var(std::floor(a.val())); }
#endif

template <typename T, require_eigen_t<T>* = nullptr>
inline auto floor(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (no chunked route takes a var_value: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("floor", ::nico::chunked_functions::elements_of_an_operand(a));
#endif
  return var_value<T>(a.val().array().floor().matrix());

}

}  // namespace math
}  // namespace stan
#endif
