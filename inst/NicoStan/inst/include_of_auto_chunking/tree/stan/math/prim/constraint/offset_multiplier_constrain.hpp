#ifndef STAN_MATH_PRIM_CONSTRAINT_OFFSET_MULTIPLIER_CONSTRAIN_HPP
#define STAN_MATH_PRIM_CONSTRAINT_OFFSET_MULTIPLIER_CONSTRAIN_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/fma.hpp>
#include <stan/math/prim/constraint/identity_constrain.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/functor/apply.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>
#include <stan/math/prim/fun/max_size.hpp>
//// (auto-chunking: a plain column of vars with one offset and one multiplier of numbers, read by chunks, runs Stan's
////  own body below chunk by chunk, NicoStan/auto_chunking_in_var/functions/offset_multiplier_constrain.hpp)
#define NICO_AN_OFFSET_MULTIPLIER_RUN_BY_CHUNKS(T, M, S)                                                      \
  (stan::is_eigen_col_vector<T>::value && stan::is_var<stan::value_type_t<T>>::value                        \
   && std::is_same<std::decay_t<T>, stan::plain_type_t<T>>::value && std::is_arithmetic<std::decay_t<M>>::value \
   && std::is_arithmetic<std::decay_t<S>>::value)
#endif

namespace stan {
namespace math {

/**
 * Return the linearly transformed value for the specified unconstrained input
 * and specified offset and multiplier.
 *
 * <p>The transform applied is
 *
 * <p>\f$f(x) = mu + sigma * x\f$
 *
 * <p>where mu is the offset and sigma is the multiplier.
 *
 * <p>If the offset is zero and the multiplier is one this
 * reduces to <code>identity_constrain(x)</code>.
 *
 * @tparam T type of scalar
 * @tparam M type of offset
 * @tparam S type of multiplier
 * @param[in] x Unconstrained scalar input
 * @param[in] mu offset of constrained output
 * @param[in] sigma multiplier of constrained output
 * @return linear transformed value corresponding to inputs
 * @throw std::domain_error if sigma <= 0
 * @throw std::domain_error if mu is not finite
 */
template <typename T, typename M, typename S,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T, M, S>* = nullptr>
inline auto offset_multiplier_constrain(const T& x, const M& mu,
                                        const S& sigma) {
  const auto& mu_ref = to_ref(mu);
  const auto& sigma_ref = to_ref(sigma);
  if (is_matrix<T>::value && is_matrix<M>::value) {
    check_matching_dims("offset_multiplier_constrain", "x", x, "mu", mu);
  }
  if (is_matrix<T>::value && is_matrix<S>::value) {
    check_matching_dims("offset_multiplier_constrain", "x", x, "sigma", sigma);
  } else if (is_matrix<M>::value && is_matrix<S>::value) {
    check_matching_dims("offset_multiplier_constrain", "mu", mu, "sigma",
                        sigma);
  }

  check_finite("offset_multiplier_constrain", "offset", value_of_rec(mu_ref));
  check_positive_finite("offset_multiplier_constrain", "multiplier",
                        value_of_rec(sigma_ref));
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (NICO_AN_OFFSET_MULTIPLIER_RUN_BY_CHUNKS(T, M, S)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
      return plain_type_t<T>(::nico::chunked_functions::offset_multiplier_constrain_by_chunks<false>(
          static_cast<double>(mu), static_cast<double>(sigma), x, nullptr));
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("offset_multiplier_constrain",
                                                                  static_cast<long>(x.size()));
    return plain_type_t<T>(fma(sigma_ref, x, mu_ref));
  } else if constexpr ((std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                        || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value
                        || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value)
                       && stan::is_stan_scalar<std::decay_t<M>>::value
                       && stan::is_stan_scalar<std::decay_t<S>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
        if (::nico::chunked_functions::rows_are_read_by_chunks(x)) {
          return ::nico::chunked_functions::offset_multiplier_constrain_with_var_scalars_by_chunks<false>(mu,
                                                                                                           sigma,
                                                                                                           x,
                                                                                                           nullptr);
        }
      } else {
        const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
        if (!storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
          return ::nico::chunked_functions::offset_multiplier_constrain_with_var_scalars_by_chunks<false>(mu,
                                                                                                           sigma,
                                                                                                           x,
                                                                                                           nullptr);
        }
      }
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "offset_multiplier_constrain", static_cast<long>(stan::math::max_size(x, mu, sigma)));
    return fma(sigma_ref, x, mu_ref);
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "offset_multiplier_constrain", static_cast<long>(stan::math::max_size(x, mu, sigma)));
    return fma(sigma_ref, x, mu_ref);
  }
#else
  return fma(sigma_ref, x, mu_ref);
#endif
}

/**
 * Return the linearly transformed value for the specified unconstrained input
 * and specified offset and multiplier, incrementing the specified
 * reference with the log absolute Jacobian determinant of the
 * transform.
 *
 * <p>The transform applied is
 *
 * <p>\f$f(x) = mu + sigma * x\f$
 *
 * <p>where mu is the offset and sigma is the multiplier.
 *
 * If the offset is zero and multiplier is one, this function
 * reduces to <code>identity_constraint(x, lp)</code>.
 *
 * @tparam T type of scalar
 * @tparam M type of offset
 * @tparam S type of multiplier
 * @param[in] x Unconstrained scalar input
 * @param[in] mu offset of constrained output
 * @param[in] sigma multiplier of constrained output
 * @param[in,out] lp Reference to log probability to increment.
 * @return linear transformed value corresponding to inputs
 * @throw std::domain_error if sigma <= 0
 * @throw std::domain_error if mu is not finite
 */
template <typename T, typename M, typename S,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T, M, S>* = nullptr>
inline auto offset_multiplier_constrain(const T& x, const M& mu, const S& sigma,
                                        return_type_t<T, M, S>& lp) {
  const auto& mu_ref = to_ref(mu);
  const auto& sigma_ref = to_ref(sigma);
  if (is_matrix<T>::value && is_matrix<M>::value) {
    check_matching_dims("offset_multiplier_constrain", "x", x, "mu", mu);
  }
  if (is_matrix<T>::value && is_matrix<S>::value) {
    check_matching_dims("offset_multiplier_constrain", "x", x, "sigma", sigma);
  } else if (is_matrix<M>::value && is_matrix<S>::value) {
    check_matching_dims("offset_multiplier_constrain", "mu", mu, "sigma",
                        sigma);
  }

  check_finite("offset_multiplier_constrain", "offset", value_of_rec(mu_ref));
  check_positive_finite("offset_multiplier_constrain", "multiplier",
                        value_of_rec(sigma_ref));
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (NICO_AN_OFFSET_MULTIPLIER_RUN_BY_CHUNKS(T, M, S)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
      //// (the chunked file adds stock's lp += multiply_log(N, sigma) itself)
      return plain_type_t<T>(::nico::chunked_functions::offset_multiplier_constrain_by_chunks<true>(
          static_cast<double>(mu), static_cast<double>(sigma), x, &lp));
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("offset_multiplier_constrain",
                                                                  static_cast<long>(x.size()));
    lp += sum(multiply_log(math::size(x), sigma_ref));
    return plain_type_t<T>(fma(sigma_ref, x, mu_ref));
  } else if constexpr ((std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                        || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value
                        || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value)
                       && stan::is_stan_scalar<std::decay_t<M>>::value
                       && stan::is_stan_scalar<std::decay_t<S>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
        if (::nico::chunked_functions::rows_are_read_by_chunks(x)) {
          return ::nico::chunked_functions::offset_multiplier_constrain_with_var_scalars_by_chunks<true>(mu,
                                                                                                          sigma,
                                                                                                          x,
                                                                                                          &lp);
        }
      } else {
        const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
        if (!storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
          return ::nico::chunked_functions::offset_multiplier_constrain_with_var_scalars_by_chunks<true>(mu,
                                                                                                          sigma,
                                                                                                          x,
                                                                                                          &lp);
        }
      }
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "offset_multiplier_constrain", static_cast<long>(stan::math::max_size(x, mu, sigma)));
    lp += sum(multiply_log(math::size(x), sigma_ref));
    return fma(sigma_ref, x, mu_ref);
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "offset_multiplier_constrain", static_cast<long>(stan::math::max_size(x, mu, sigma)));
    if (math::size(sigma_ref) == 1) {
      lp += sum(multiply_log(math::size(x), sigma_ref));
    } else {
      lp += sum(log(sigma_ref));
    }
    return fma(sigma_ref, x, mu_ref);
  }
#else
  if (math::size(sigma_ref) == 1) {
    lp += sum(multiply_log(math::size(x), sigma_ref));
  } else {
    lp += sum(log(sigma_ref));
  }
  return fma(sigma_ref, x, mu_ref);
#endif
}

/**
 * Overload for array of x and non-array mu and sigma
 */
template <typename T, typename M, typename S,
          require_all_not_std_vector_t<M, S>* = nullptr>
inline auto offset_multiplier_constrain(const std::vector<T>& x, const M& mu,
                                        const S& sigma) {
  std::vector<
      plain_type_t<decltype(offset_multiplier_constrain(x[0], mu, sigma))>>
      ret;
  ret.reserve(x.size());
  const auto& mu_ref = to_ref(mu);
  const auto& sigma_ref = to_ref(sigma);
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu_ref, sigma_ref));
  }
  return ret;
}

/**
 * Overload for array of x and non-array mu and sigma with lp
 */
template <typename T, typename M, typename S,
          require_all_not_std_vector_t<M, S>* = nullptr>
inline auto offset_multiplier_constrain(const std::vector<T>& x, const M& mu,
                                        const S& sigma,
                                        return_type_t<T, M, S>& lp) {
  std::vector<
      plain_type_t<decltype(offset_multiplier_constrain(x[0], mu, sigma, lp))>>
      ret;
  ret.reserve(x.size());
  const auto& mu_ref = to_ref(mu);
  const auto& sigma_ref = to_ref(sigma);
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu_ref, sigma_ref, lp));
  }
  return ret;
}

/**
 * Overload for array of x and sigma and non-array mu
 */
template <typename T, typename M, typename S,
          require_not_std_vector_t<M>* = nullptr>
inline auto offset_multiplier_constrain(const std::vector<T>& x, const M& mu,
                                        const std::vector<S>& sigma) {
  check_matching_dims("offset_multiplier_constrain", "x", x, "sigma", sigma);
  std::vector<
      plain_type_t<decltype(offset_multiplier_constrain(x[0], mu, sigma[0]))>>
      ret;
  ret.reserve(x.size());
  const auto& mu_ref = to_ref(mu);
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu_ref, sigma[i]));
  }
  return ret;
}

/**
 * Overload for array of x and sigma and non-array mu with lp
 */
template <typename T, typename M, typename S,
          require_not_std_vector_t<M>* = nullptr>
inline auto offset_multiplier_constrain(const std::vector<T>& x, const M& mu,
                                        const std::vector<S>& sigma,
                                        return_type_t<T, M, S>& lp) {
  check_matching_dims("offset_multiplier_constrain", "x", x, "sigma", sigma);
  std::vector<plain_type_t<decltype(
      offset_multiplier_constrain(x[0], mu, sigma[0], lp))>>
      ret;
  ret.reserve(x.size());
  const auto& mu_ref = to_ref(mu);
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu_ref, sigma[i], lp));
  }
  return ret;
}

/**
 * Overload for array of x and mu and non-array sigma
 */
template <typename T, typename M, typename S,
          require_not_std_vector_t<S>* = nullptr>
inline auto offset_multiplier_constrain(const std::vector<T>& x,
                                        const std::vector<M>& mu,
                                        const S& sigma) {
  check_matching_dims("offset_multiplier_constrain", "x", x, "mu", mu);
  std::vector<
      plain_type_t<decltype(offset_multiplier_constrain(x[0], mu[0], sigma))>>
      ret;
  ret.reserve(x.size());
  const auto& sigma_ref = to_ref(sigma);
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu[i], sigma_ref));
  }
  return ret;
}

/**
 * Overload for array of x and mu and non-array sigma with lp
 */
template <typename T, typename M, typename S,
          require_not_std_vector_t<S>* = nullptr>
inline auto offset_multiplier_constrain(const std::vector<T>& x,
                                        const std::vector<M>& mu,
                                        const S& sigma,
                                        return_type_t<T, M, S>& lp) {
  check_matching_dims("offset_multiplier_constrain", "x", x, "mu", mu);
  std::vector<plain_type_t<decltype(
      offset_multiplier_constrain(x[0], mu[0], sigma, lp))>>
      ret;
  ret.reserve(x.size());
  const auto& sigma_ref = to_ref(sigma);
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu[i], sigma_ref, lp));
  }
  return ret;
}

/**
 * Overload for array of x, mu, and sigma
 */
template <typename T, typename M, typename S>
inline auto offset_multiplier_constrain(const std::vector<T>& x,
                                        const std::vector<M>& mu,
                                        const std::vector<S>& sigma) {
  check_matching_dims("offset_multiplier_constrain", "x", x, "mu", mu);
  check_matching_dims("offset_multiplier_constrain", "x", x, "sigma", sigma);
  std::vector<plain_type_t<decltype(
      offset_multiplier_constrain(x[0], mu[0], sigma[0]))>>
      ret;
  ret.reserve(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu[i], sigma[i]));
  }
  return ret;
}

/**
 * Overload for array of x, mu, and sigma with lp
 */
template <typename T, typename M, typename S>
inline auto offset_multiplier_constrain(const std::vector<T>& x,
                                        const std::vector<M>& mu,
                                        const std::vector<S>& sigma,
                                        return_type_t<T, M, S>& lp) {
  check_matching_dims("offset_multiplier_constrain", "x", x, "mu", mu);
  check_matching_dims("offset_multiplier_constrain", "x", x, "sigma", sigma);
  std::vector<plain_type_t<decltype(
      offset_multiplier_constrain(x[0], mu[0], sigma[0], lp))>>
      ret;
  ret.reserve(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    ret.emplace_back(offset_multiplier_constrain(x[i], mu[i], sigma[i], lp));
  }
  return ret;
}

/**
 * Return the linearly transformed value for the specified unconstrained input
 * and specified offset and multiplier. If the `Jacobian` parameter is `true`,
 * the log density accumulator is incremented with the log absolute Jacobian
 * determinant of the transform.  All of the transforms are specified with their
 * Jacobians in the *Stan Reference Manual* chapter Constraint Transforms.
 *
 * @tparam Jacobian if `true`, increment log density accumulator with log
 * absolute Jacobian determinant of constraining transform
 * @tparam T A type inheriting from `Eigen::EigenBase`, a `var_value` with inner
 * type inheriting from `Eigen::EigenBase`, a standard vector, or a scalar
 * @tparam M A type inheriting from `Eigen::EigenBase`, a `var_value` with inner
 * type inheriting from `Eigen::EigenBase`, a standard vector, or a scalar
 * @tparam S A type inheriting from `Eigen::EigenBase`, a `var_value` with inner
 * type inheriting from `Eigen::EigenBase`, a standard vector, or a scalar
 * @param[in] x Unconstrained scalar input
 * @param[in] mu offset of constrained output
 * @param[in] sigma multiplier of constrained output
 * @param[in, out] lp log density accumulator
 * @return linear transformed value corresponding to inputs
 * @throw std::domain_error if sigma <= 0
 * @throw std::domain_error if mu is not finite
 */
template <bool Jacobian, typename T, typename M, typename S>
inline auto offset_multiplier_constrain(const T& x, const M& mu, const S& sigma,
                                        return_type_t<T, M, S>& lp) {
  if (Jacobian) {
    return offset_multiplier_constrain(x, mu, sigma, lp);
  } else {
    return offset_multiplier_constrain(x, mu, sigma);
  }
}

}  // namespace math
}  // namespace stan

#endif
