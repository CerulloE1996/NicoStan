#ifndef STAN_MATH_PRIM_CONSTRAINT_UNIT_VECTOR_FREE_HPP
#define STAN_MATH_PRIM_CONSTRAINT_UNIT_VECTOR_FREE_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/unit_vector_free_declared.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Transformation of a unit length vector to a "free" vector
 * However, we are just fixing the unidentified radius to 1.
 * Thus, the transformation is just the identity
 *
 * @tparam EigVec A type derived from `EigenBase` with 1 compile time row or
 * column.
 * @param x unit vector of dimension K
 * @return Unit vector of dimension K considered "free"
 */
template <typename EigVec, require_eigen_col_vector_t<EigVec>* = nullptr>
inline auto unit_vector_free(EigVec&& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a plain column of vars: Stan's own body chunk by chunk, functions/unit_vector_free.hpp)
  if constexpr (is_var<value_type_t<std::decay_t<EigVec>>>::value) {
    if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
      return ::nico::chunked_functions::unit_vector_free_by_chunks(x);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("unit_vector_free", static_cast<long>(x.size()));
#endif
  auto&& x_ref = to_ref(std::forward<EigVec>(x));
  check_unit_vector("stan::math::unit_vector_free", "Unit vector variable",
                    x_ref);
  return x_ref;
}

/**
 * Overload of `unit_vector_free()` to untransform each Eigen vector
 * in a standard vector.
 * @tparam T A standard vector with with a `value_type` which inherits from
 *  `Eigen::MatrixBase` with compile time rows or columns equal to 1.
 * @param x The standard vector to untransform.
 */
template <typename T, require_std_vector_t<T>* = nullptr>
auto unit_vector_free(const T& x) {
  return apply_vector_unary<T>::apply(
      x, [](auto&& v) { return unit_vector_free(v); });
}

}  // namespace math
}  // namespace stan

#endif
