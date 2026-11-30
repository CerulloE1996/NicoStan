#ifndef STAN_MATH_REV_FUN_TRIGAMMA_HPP
#define STAN_MATH_REV_FUN_TRIGAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/floor.hpp>
#include <stan/math/rev/fun/sin.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/fun/inv_square.hpp>
#include <stan/math/prim/fun/trigamma.hpp>

namespace stan {
namespace math {

/**
 * Return the value of the trigamma function at the specified
 * argument (i.e., the second derivative of the log Gamma function
 * at the specified argument).
 *
 * @param u argument
 * @return trigamma function at argument
 */
#ifdef NICOSTAN_AUTO_CHUNKING
inline stan::math::var trigamma(const stan::math::var& u) {
  if (::nico::chunked_var::scalar_call_reads_a_handle(u, 0.0)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_trigamma>(u, 0.0);
  }
  return trigamma_impl(u);
}
#else
inline var trigamma(const var& u) { return trigamma_impl(u); }
#endif

}  // namespace math
}  // namespace stan
#endif
