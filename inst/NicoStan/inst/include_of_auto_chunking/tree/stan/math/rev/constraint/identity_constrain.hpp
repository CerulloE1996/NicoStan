#ifndef STAN_MATH_REV_CONSTRAINT_IDENTITY_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_IDENTITY_CONSTRAIN_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/constraint/identity_constrain.hpp>
#include <stan/math/rev/fun/to_var_value.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
namespace stan {
namespace math {

/**
 * Returns the result of applying the identity constraint
 * transform to the input. This specialization handles convert Eigen matrices
 * of doubles to var matrix types.
 *
 * @tparam T Any type.
 * @tparam Types Any type with one of `T` and `Types` being a `var_value`
 * matrix.
 * @param[in] x object
 * @return transformed input
 */
template <typename T, typename... Types,
          require_eigen_vt<std::is_arithmetic, T>* = nullptr,
          require_any_var_matrix_t<T, Types...>* = nullptr>
inline auto identity_constrain(T&& x, Types&&... /* args */) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value result: the engine has no var_value result held over its stores for this route yet, so Stan's own
  ////  whole body (a new var_value of x.size() elements) never runs above min(50, chunk_size) elements: a named error)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("identity_constrain", static_cast<long>(x.size()));
#endif
  return var_value<plain_type_t<T>>(x);
}

template <typename T, typename... Types, require_eigen_vt<is_var, T>* = nullptr,
          require_any_var_matrix_t<T, Types...>* = nullptr>
inline auto identity_constrain(T&& x, Types&&... /* args */) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as the entry above: to_var_value's whole-size arena copy of x and its reverse callback)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("identity_constrain", static_cast<long>(x.size()));
#endif
  return to_var_value(x);
}

template <typename T, typename... Types, require_var_matrix_t<T>* = nullptr,
          require_any_var_matrix_t<T, Types...>* = nullptr>
inline auto identity_constrain(T&& x, Types&&... /* args */) {
  return x;
}

}  // namespace math
}  // namespace stan

#endif
