#ifndef STAN_MATH_PRIM_CONSTRAINT_POSITIVE_FREE_HPP
#define STAN_MATH_PRIM_CONSTRAINT_POSITIVE_FREE_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_free_declared.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the unconstrained value corresponding to the specified
 * positive-constrained value.
 *
 * <p>The transform is the inverse of the transform \f$f\f$ applied by
 * <code>positive_constrain(T)</code>, namely
 *
 * <p>\f$f^{-1}(x) = \log(x)\f$.
 *
 * <p>The input is validated using <code>check_positive()</code>.
 *
 * @param y Input scalar.
 * @return Unconstrained value that produces the input when constrained.
 * @tparam T Type of scalar.
 * @throw std::domain_error if the variable is negative
 */
template <typename T>
inline T positive_free(const T& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (stan::is_eigen_col_vector<T>::value && stan::is_var<stan::value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, stan::plain_type_t<T>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))
        && ::nico::chunked_functions::elementwise_constrain_runs_by_chunks(y)) {
      return ::nico::chunked_functions::positive_free_by_chunks(y);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_free",
                                                                static_cast<long>(stan::math::size(y)));
#endif
  check_positive("positive_free", "Positive variable", y);
  return log(y);
}

}  // namespace math
}  // namespace stan
#endif
