#ifndef STAN_MATH_PRIM_PROB_POISSON_LOG_GLM_LPMF_HPP
#define STAN_MATH_PRIM_PROB_POISSON_LOG_GLM_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <algorithm>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/isfinite.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

//// (NicoStan, 25 Nov: the old fixed 32-row workspace struct and the route that used it (both already under #if 0)
////  are removed; the rows run chunk by chunk at the calculator's chunk size through
////  functions/poisson_log_glm_lpmf.hpp; the copy of this file before the edit is in
////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)

/** \ingroup multivar_dists
 * Returns the log PMF of the Generalized Linear Model (GLM)
 * with Poisson distribution and log link function.
 * The idea is that poisson_log_glm_lpmf(y, x, alpha, beta) should
 * compute a more efficient version of poisson_log_lpmf(y, alpha + x * beta)
 * by using analytically simplified gradients.
 * If containers are supplied, returns the log sum of the probabilities.
 *
 * @tparam T_y type of vector of variates (labels), integers >=0;
 * this can also be a single positive integer;
 * @tparam T_x type the matrix of independent variables (features)
 * @tparam T_x_rows compile-time number of rows of `x`. It can be either
 * `-1` or 1.
 * @tparam T_alpha type of the intercept(s);
 * this can be a vector (of the same length as y) of intercepts or a single
 * value (for models with constant intercept);
 * @tparam T_beta type of the weight vector;
 * this can also be a single value;
 * @param y positive integer scalar or vector parameter. If it is a scalar it
 * will be broadcast - used for all instances.
 * @param x design matrix or row vector. If it is a row vector it will be
 * broadcast - used for all instances.
 * @param alpha intercept (in log odds)
 * @param beta weight vector
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if x, beta or alpha is infinite.
 * @throw std::domain_error if y is negative.
 * @throw std::invalid_argument if container sizes mismatch.
 */
template <bool propto, typename T_y, typename T_x, typename T_alpha,
          typename T_beta, require_matrix_t<T_x>* = nullptr>
return_type_t<T_x, T_alpha, T_beta> poisson_log_glm_lpmf(const T_y& y,
                                                         const T_x& x,
                                                         const T_alpha& alpha,
                                                         const T_beta& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/poisson_log_glm_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  counts and x read in place, beta a plain column)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_alpha, T_beta>::value
                && ::nico::chunked_functions::counts_read_in_place<T_y>::value
                && ::nico::chunked_functions::matrix_read_in_place<T_x>::value
                && stan::is_eigen_col_vector<std::decay_t<T_beta>>::value) {
    //// (cut SB4b: the size test on what stock's body makes, the count of the stop below: the N instances, the larger
    ////  of x's rows and y's size, plus x and beta when they are vars; a row x broadcast takes no route)
    const long nico_rows = static_cast<long>(x.rows());
    const long nico_instances = nico_rows > static_cast<long>(stan::math::size(y)) ? nico_rows : static_cast<long>(stan::math::size(y));
    const long nico_elements = nico_instances + (stan::is_constant_all<T_x>::value ? 0L : static_cast<long>(x.size())) + (stan::is_constant_all<T_beta>::value ? 0L : static_cast<long>(stan::math::size(beta)));
    if (::nico::chunked_functions::runs_by_chunks(std::decay_t<T_x>::RowsAtCompileTime == 1 ? 1L : nico_elements)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::poisson_log_glm_lpmf_by_chunks<propto>(y, x, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_x, T_alpha, T_beta> {
#endif

  using Eigen::Array;
  using Eigen::Matrix;
  using std::exp;
  using std::isfinite;
  constexpr int T_x_rows = T_x::RowsAtCompileTime;
  using T_xbeta_partials = partials_return_t<T_x, T_beta>;
  using T_partials_return = partials_return_t<T_y, T_x, T_alpha, T_beta>;
  using T_theta_tmp =
      typename std::conditional_t<T_x_rows == 1, T_partials_return,
                                  Array<T_partials_return, -1, 1>>;
  using T_xbeta_tmp =
      typename std::conditional_t<T_x_rows == 1, T_xbeta_partials,
                                  Array<T_xbeta_partials, -1, 1>>;
  using T_x_ref = ref_type_if_not_constant_t<T_x>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_alpha>;
  using T_beta_ref = ref_type_if_not_constant_t<T_beta>;

  const size_t N_instances = T_x_rows == 1 ? stan::math::size(y) : x.rows();
  const size_t N_attributes = x.cols();

  static constexpr const char* function = "poisson_log_glm_lpmf";
  check_consistent_size(function, "Vector of dependent variables", y,
                        N_instances);
  check_consistent_size(function, "Weight vector", beta, N_attributes);
  check_consistent_size(function, "Vector of intercepts", alpha, N_instances);
  const auto& y_ref = to_ref(y);
  check_nonnegative(function, "Vector of dependent variables", y_ref);

  if (size_zero(y)) {
    return 0;
  }
  if (!include_summand<propto, T_x, T_alpha, T_beta>::value) {
    return 0;
  }

  T_x_ref x_ref = x;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

  const auto& y_val = value_of(y_ref);
  const auto& x_val = to_ref_if<!is_constant<T_beta>::value>(value_of(x_ref));
  const auto& alpha_val = value_of(alpha_ref);
  const auto& beta_val = value_of(beta_ref);

  const auto& y_val_vec = to_ref(as_column_vector_or_scalar(y_val));
  const auto& alpha_val_vec = as_column_vector_or_scalar(alpha_val);
  const auto& beta_val_vec = to_ref_if<!is_constant<T_x>::value>(
      as_column_vector_or_scalar(beta_val));

  Array<T_partials_return, -1, 1> theta(N_instances);
  if (T_x_rows == 1) {
    T_theta_tmp theta_tmp
        = forward_as<T_xbeta_tmp>((x_val * beta_val_vec).coeff(0, 0));
    theta = theta_tmp + as_array_or_scalar(alpha_val_vec);
  } else {
    theta = x_val * beta_val_vec;
    theta += as_array_or_scalar(alpha_val_vec);
  }

  Matrix<T_partials_return, -1, 1> theta_derivative
      = as_array_or_scalar(y_val_vec) - exp(theta.array());
  T_partials_return theta_derivative_sum = sum(theta_derivative);
  if (!isfinite(theta_derivative_sum)) {
    check_finite(function, "Weight vector", beta);
    check_finite(function, "Intercept", alpha);
    check_finite(function, "Matrix of independent variables", theta);
  }

  T_partials_return logp(0);
  if (include_summand<propto>::value) {
    logp -= sum(lgamma(as_array_or_scalar(y_val_vec) + 1));
  }

  logp += sum(as_array_or_scalar(y_val_vec) * theta.array()
              - exp(theta.array()));

  auto ops_partials = make_partials_propagator(x_ref, alpha_ref, beta_ref);
  // Compute the necessary derivatives.
  if (!is_constant_all<T_beta>::value) {
    if (T_x_rows == 1) {
      edge<2>(ops_partials).partials_
          = forward_as<Matrix<T_partials_return, 1, -1>>(
              theta_derivative.sum() * x_val);
    } else {
      partials<2>(ops_partials) = x_val.transpose() * theta_derivative;
    }
  }
  if (!is_constant_all<T_x>::value) {
    if (T_x_rows == 1) {
      edge<0>(ops_partials).partials_
          = forward_as<Array<T_partials_return, -1, T_x_rows>>(
              beta_val_vec * theta_derivative.sum());
    } else {
      edge<0>(ops_partials).partials_
          = (beta_val_vec * theta_derivative.transpose()).transpose();
    }
  }
  if (!is_constant_all<T_alpha>::value) {
    if (is_vector<T_alpha>::value) {
      partials<1>(ops_partials) = theta_derivative;
    } else {
      partials<1>(ops_partials)[0] = theta_derivative_sum;
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(x), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_glm_lpmf>(y, x, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_glm_lpmf, propto>(
          [](const auto&... nico_a) { return poisson_log_glm_lpmf<propto>(nico_a...); }, y, x, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(x), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_log_glm_lpmf<propto>(nico_a...); }(y, x, alpha, beta));
    } else {
      //// (cut SB4: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more; the count of the gate above, what stock's body makes: the N instances, plus x and beta when vars)
      const long nico_rows = static_cast<long>(x.rows());
      const long nico_instances = nico_rows > static_cast<long>(stan::math::size(y)) ? nico_rows : static_cast<long>(stan::math::size(y));
      const long nico_elements = nico_instances + (stan::is_constant_all<T_x>::value ? 0L : static_cast<long>(x.size())) + (stan::is_constant_all<T_beta>::value ? 0L : static_cast<long>(stan::math::size(beta)));
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_log_glm_lpmf", nico_elements);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_x, typename T_alpha, typename T_beta>
inline return_type_t<T_x, T_alpha, T_beta> poisson_log_glm_lpmf(
    const T_y& y, const T_x& x, const T_alpha& alpha, const T_beta& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same entry in the overload without propto, before the engine's route can take the call)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_alpha, T_beta>::value
                && ::nico::chunked_functions::counts_read_in_place<T_y>::value
                && ::nico::chunked_functions::matrix_read_in_place<T_x>::value
                && stan::is_eigen_col_vector<std::decay_t<T_beta>>::value) {
    //// (cut SB4b: the size test on what stock's body makes, the count of the stop below: the N instances, the larger
    ////  of x's rows and y's size, plus x and beta when they are vars; a row x broadcast takes no route)
    const long nico_rows = static_cast<long>(x.rows());
    const long nico_instances = nico_rows > static_cast<long>(stan::math::size(y)) ? nico_rows : static_cast<long>(stan::math::size(y));
    const long nico_elements = nico_instances + (stan::is_constant_all<T_x>::value ? 0L : static_cast<long>(x.size())) + (stan::is_constant_all<T_beta>::value ? 0L : static_cast<long>(stan::math::size(beta)));
    if (::nico::chunked_functions::runs_by_chunks(std::decay_t<T_x>::RowsAtCompileTime == 1 ? 1L : nico_elements)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::poisson_log_glm_lpmf_by_chunks<false>(y, x, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_x, T_alpha, T_beta> {
#endif

  return poisson_log_glm_lpmf<false>(y, x, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(x), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_glm_lpmf>(y, x, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_glm_lpmf, false>(
          [](const auto&... nico_a) { return poisson_log_glm_lpmf(nico_a...); }, y, x, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(x), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_log_glm_lpmf(nico_a...); }(y, x, alpha, beta));
    } else {
      //// (cut SB4: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more; the count of the gate above, what stock's body makes: the N instances, plus x and beta when vars)
      const long nico_rows = static_cast<long>(x.rows());
      const long nico_instances = nico_rows > static_cast<long>(stan::math::size(y)) ? nico_rows : static_cast<long>(stan::math::size(y));
      const long nico_elements = nico_instances + (stan::is_constant_all<T_x>::value ? 0L : static_cast<long>(x.size())) + (stan::is_constant_all<T_beta>::value ? 0L : static_cast<long>(stan::math::size(beta)));
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_log_glm_lpmf", nico_elements);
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
