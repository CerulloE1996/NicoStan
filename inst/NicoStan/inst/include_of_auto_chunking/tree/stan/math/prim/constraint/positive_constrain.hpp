#ifndef STAN_MATH_PRIM_CONSTRAINT_POSITIVE_CONSTRAIN_HPP
#define STAN_MATH_PRIM_CONSTRAINT_POSITIVE_CONSTRAIN_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_constrain_declared.hpp>
//// (auto-chunking: a plain column of vars, read by chunks, runs Stan's own body below chunk by chunk,
////  NicoStan/auto_chunking_in_var/functions/positive_constrain.hpp)
#define NICO_A_PLAIN_COLUMN_OF_VARS_FOR_POSITIVE_CONSTRAIN(T)                                   \
  (stan::is_eigen_col_vector<T>::value && stan::is_var<stan::value_type_t<T>>::value          \
   && std::is_same<std::decay_t<T>, stan::plain_type_t<T>>::value)
#endif

namespace stan {
namespace math {

/**
 * Return the positive value for the specified unconstrained input.
 *
 * <p>The transform applied is
 *
 * <p>\f$f(x) = \exp(x)\f$.
 *
 * @param x Arbitrary input scalar or container.
 * @return Input transformed to be positive.
 */
template <typename T>
inline auto positive_constrain(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (NICO_A_PLAIN_COLUMN_OF_VARS_FOR_POSITIVE_CONSTRAIN(T)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
      return plain_type_t<T>(::nico::chunked_functions::positive_constrain_by_chunks<false>(x, nullptr));
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain", static_cast<long>(x.size()));
    return plain_type_t<T>(exp(x));
  } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::positive_constrain_by_chunks<false>(x, nullptr);
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain", static_cast<long>(x.size()));
    return exp(x);
  } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value) {
    const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
      return ::nico::chunked_functions::positive_constrain_by_chunks<false>(x, nullptr);
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain", static_cast<long>(x.size()));
    return exp(x);
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain",
                                                                  static_cast<long>(stan::math::size(x)));
    return exp(x);
  }
#else
  return exp(x);
#endif
}

/**
 * Return the positive value for the specified unconstrained input,
 * incrementing the scalar reference with the log absolute
 * Jacobian determinant.
 *
 * <p>See <code>positive_constrain(T)</code> for details
 * of the transform.  The log absolute Jacobian determinant is
 *
 * <p>\f$\log | \frac{d}{dx} \mbox{exp}(x) |
 *    = \log | \mbox{exp}(x) | =  x\f$.
 *
 * @tparam T type of unconstrained value
 * @param x unconstrained value or container
 * @param lp log density reference.
 * @return positive constrained version of unconstrained value(s)
 */
template <typename T, typename S>
inline auto positive_constrain(const T& x, S& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (NICO_A_PLAIN_COLUMN_OF_VARS_FOR_POSITIVE_CONSTRAIN(T) && std::is_same<S, stan::math::var>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
      return plain_type_t<T>(::nico::chunked_functions::positive_constrain_by_chunks<true>(x, &lp));
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain", static_cast<long>(x.size()));
    lp += sum(x);
    return plain_type_t<T>(exp(x));
  } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value
                       && std::is_same<S, stan::math::var>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::positive_constrain_by_chunks<true>(x, &lp);
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain", static_cast<long>(x.size()));
    lp += sum(x);
    return exp(x);
  } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                       && std::is_same<S, stan::math::var>::value) {
    const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
      return ::nico::chunked_functions::positive_constrain_by_chunks<true>(x, &lp);
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain", static_cast<long>(x.size()));
    lp += sum(x);
    return exp(x);
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_constrain",
                                                                  static_cast<long>(stan::math::size(x)));
    lp += sum(x);
    return exp(x);
  }
#else
  lp += sum(x);
  return exp(x);
#endif
}

/**
 * Return the positive value for the specified unconstrained input. If the
 * `Jacobian` parameter is `true`, the log density accumulator is incremented
 * with the log absolute Jacobian determinant of the transform.  All of the
 * transforms are specified with their Jacobians in the *Stan Reference Manual*
 * chapter Constraint Transforms.
 *
 * @tparam Jacobian if `true`, increment log density accumulator with log
 * absolute Jacobian determinant of constraining transform
 * @tparam T A type inheriting from `Eigen::EigenBase`, a `var_value` with inner
 * type inheriting from `Eigen::EigenBase`, a standard vector, or a scalar
 * @param x unconstrained value or container
 * @param[in, out] lp log density accumulator
 * @return positive constrained version of unconstrained value(s)
 */
template <bool Jacobian, typename T, require_not_std_vector_t<T>* = nullptr>
inline auto positive_constrain(const T& x, return_type_t<T>& lp) {
  if (Jacobian) {
    return positive_constrain(x, lp);
  } else {
    return positive_constrain(x);
  }
}

/**
 * Return the positive value for the specified unconstrained input. If the
 * `Jacobian` parameter is `true`, the log density accumulator is incremented
 * with the log absolute Jacobian determinant of the transform.  All of the
 * transforms are specified with their Jacobians in the *Stan Reference Manual*
 * chapter Constraint Transforms.
 *
 * @tparam Jacobian if `true`, increment log density accumulator with log
 * absolute Jacobian determinant of constraining transform
 * @tparam T A standard vector with inner type inheriting from
 * `Eigen::EigenBase`, a `var_value` with inner type inheriting from
 * `Eigen::EigenBase`, a standard vector, or a scalar
 * @param x unconstrained value or container
 * @param[in, out] lp log density accumulator
 * @return positive constrained version of unconstrained value(s)
 */
template <bool Jacobian, typename T, require_std_vector_t<T>* = nullptr>
inline auto positive_constrain(const T& x, return_type_t<T>& lp) {
  return apply_vector_unary<T>::apply(
      x, [&lp](auto&& v) { return positive_constrain<Jacobian>(v, lp); });
}

}  // namespace math
}  // namespace stan

#endif
