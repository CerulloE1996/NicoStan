#ifndef STAN_MATH_PRIM_PROB_NORMAL_ID_GLM_LPDF_HPP
#define STAN_MATH_PRIM_PROB_NORMAL_ID_GLM_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/one_density_in_chunks_normal_id_glm.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/isfinite.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

namespace stan {
namespace math {


/** \ingroup multivar_dists
 * Returns the log PDF of the Generalized Linear Model (GLM)
 * with Normal distribution and id link function.
 * If containers are supplied, returns the log sum of the probabilities.
 * The idea is that normal_id_glm_lpdf(y, x, alpha, beta, sigma) should
 * compute a more efficient version of normal_lpdf(y, alpha + x * beta, sigma)
 * by using analytically simplified gradients.
 *
 * @tparam T_y type of vector of dependent variables (labels);
 * @tparam T_x type of the matrix of independent variables (features)
 * @tparam T_alpha type of the intercept(s);
 * this can be a vector (of the same length as y) of intercepts or a single
 * value (for models with constant intercept);
 * @tparam T_beta type of the weight vector;
 * this can also be a single value;
 * @tparam T_scale type of the (positive) scale(s);
 * this can be a vector (of the same length as y, for heteroskedasticity)
 * or a scalar.
 *
 * @param y scalar or vector of dependent variables. If it is a scalar it will
 * be broadcast - used for all instances.
 * @param x design matrix or row vector. If it is a row vector it will be
 * broadcast - used for all instances.
 * @param alpha intercept (in log odds)
 * @param beta weight vector
 * @param sigma (Sequence of) scale parameters for the normal
 * distribution.
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if x, beta or alpha is infinite.
 * @throw std::domain_error if the scale is not positive.
 * @throw std::invalid_argument if container sizes mismatch.
 */
template <bool propto, typename T_y, typename T_x, typename T_alpha,
          typename T_beta, typename T_scale, require_matrix_t<T_x>* = nullptr>
return_type_t<T_y, T_x, T_alpha, T_beta, T_scale> normal_id_glm_lpdf(
    const T_y& y, const T_x& x, const T_alpha& alpha, const T_beta& beta,
    const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_x, T_alpha, T_beta, T_scale> {
#endif

  using Eigen::Array;
  using Eigen::Matrix;
  using std::isfinite;
  constexpr int T_x_rows = T_x::RowsAtCompileTime;
  using T_partials_return
      = partials_return_t<T_y, T_x, T_alpha, T_beta, T_scale>;
  using T_scale_val = typename std::conditional_t<
      is_vector<T_scale>::value,
      Eigen::Array<partials_return_t<T_scale>, -1, 1>,
      partials_return_t<T_scale>>;
  using T_y_scaled_tmp =
      typename std::conditional_t<T_x_rows == 1, T_partials_return,
                                  Array<T_partials_return, -1, 1>>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_x_ref = ref_type_if_not_constant_t<T_x>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_alpha>;
  using T_beta_ref = ref_type_if_not_constant_t<T_beta>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;

  const size_t N_instances = T_x_rows == 1 ? stan::math::size(y) : x.rows();
  const size_t N_attributes = x.cols();

  static constexpr const char* function = "normal_id_glm_lpdf";
  check_consistent_size(function, "Vector of dependent variables", y,
                        N_instances);
  check_consistent_size(function, "Weight vector", beta, N_attributes);
  check_consistent_size(function, "Vector of scale parameters", sigma,
                        N_instances);
  check_consistent_size(function, "Vector of intercepts", alpha, N_instances);
  T_sigma_ref sigma_ref = sigma;

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (more than min(50, chunk_size) rows of a matrix x, some operand a var, an evaluation running and not already
  ////  inside a chunk: the rows chunk by chunk, Stan's own maths, its partials in the storage made once; see
  ////  NicoStan/auto_chunking_in_var/functions/one_density_in_chunks_normal_id_glm.hpp. Else Stan's own body below)
  ////  (NicoStan, 25 Nov: this entry, taken as it is from staging_with_the_scalar_functions, replaces the old fixed
  ////  32-row block with its whole-size partials; the copy of this file before the edit is in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if constexpr (T_x_rows != 1
                && !is_constant_all<T_y, T_x, T_alpha, T_beta, T_scale>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        //// (the engine's test is now strict, >= min(50, chunk_size), operations_piece_00.hpp:139, so N_instances is
        ////  asked as it is; the + 1 workaround of before kept as a comment)
        // && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(
        //     static_cast<long>(N_instances) + 1)
        //// (cut SB4b: the size test on what stock's body makes, the count of the stop below: the N instances, plus x
        ////  and beta when they are vars)
        && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N_instances) + (is_constant_all<T_x>::value ? 0L : static_cast<long>(x.size())) + (is_constant_all<T_beta>::value ? 0L : static_cast<long>(stan::math::size(beta))))
        && !::nico::auto_chunking::inside_a_chunk()) {
      T_y_ref y_ref = y;
      T_x_ref x_ref = x;
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      return internal::normal_id_glm_lpdf_in_chunks<propto>(
          y_ref, x_ref, alpha_ref, beta_ref, sigma_ref);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB4b: the count of the gate above, what stock's body makes: the N instances, plus x and beta when vars)
  //// (cut SB4d: only when stock's body makes something, include_summand of the call's operands; under propto an
  ////  all-data call returns 0 and is never stopped, without propto it keeps its stop)
  if constexpr (include_summand<propto, T_y, T_x, T_alpha, T_beta, T_scale>::value) {
    const long nico_elements = static_cast<long>(N_instances) + (is_constant_all<T_x>::value ? 0L : static_cast<long>(x.size())) + (is_constant_all<T_beta>::value ? 0L : static_cast<long>(stan::math::size(beta)));
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("normal_id_glm_lpdf", nico_elements);
  }
#endif

  const auto& sigma_val = value_of(sigma_ref);
  const auto& sigma_val_vec = to_ref(as_column_vector_or_scalar(sigma_val));
  check_positive_finite(function, "Scale vector", sigma_val_vec);

  if (size_zero(y, sigma)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_x, T_alpha, T_beta, T_scale>::value) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_x_ref x_ref = x;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

  const auto& y_val = value_of(y_ref);
  const auto& x_val = to_ref_if<!is_constant<T_beta>::value>(value_of(x_ref));
  const auto& alpha_val = value_of(alpha_ref);
  const auto& beta_val = value_of(beta_ref);

  const auto& y_val_vec = as_column_vector_or_scalar(y_val);
  const auto& alpha_val_vec = as_column_vector_or_scalar(alpha_val);
  const auto& beta_val_vec = to_ref_if<!is_constant<T_x>::value>(
      as_column_vector_or_scalar(beta_val));

  T_scale_val inv_sigma = 1.0 / as_array_or_scalar(sigma_val_vec);

  // the most efficient way to calculate this depends on template parameters
  T_partials_return y_scaled_sq_sum;

  Array<T_partials_return, -1, 1> y_scaled(N_instances);
  if (T_x_rows == 1) {
    T_y_scaled_tmp y_scaled_tmp
        = forward_as<T_y_scaled_tmp>((x_val * beta_val_vec).coeff(0, 0));
    y_scaled = (as_array_or_scalar(y_val_vec) - y_scaled_tmp
                - as_array_or_scalar(alpha_val_vec))
               * inv_sigma;
  } else {
    y_scaled = x_val * beta_val_vec;
    y_scaled = (as_array_or_scalar(y_val_vec) - y_scaled
                - as_array_or_scalar(alpha_val_vec))
               * inv_sigma;
  }

  auto ops_partials
      = make_partials_propagator(y_ref, x_ref, alpha_ref, beta_ref, sigma_ref);

  if (!(is_constant_all<T_y, T_x, T_beta, T_alpha, T_scale>::value)) {
    Matrix<T_partials_return, -1, 1> mu_derivative = inv_sigma * y_scaled;
    if (!is_constant_all<T_y>::value) {
      if (is_vector<T_y>::value) {
        partials<0>(ops_partials) = -mu_derivative;
      } else {
        partials<0>(ops_partials)[0] = -mu_derivative.sum();
      }
    }
    if (!is_constant_all<T_x>::value) {
      if (T_x_rows == 1) {
        edge<1>(ops_partials).partials_
            = forward_as<Array<T_partials_return, -1, T_x_rows>>(
                beta_val_vec * sum(mu_derivative));
      } else {
        edge<1>(ops_partials).partials_
            = (beta_val_vec * mu_derivative.transpose()).transpose();
      }
    }
    if (!is_constant_all<T_beta>::value) {
      if (T_x_rows == 1) {
        edge<3>(ops_partials).partials_
            = forward_as<Matrix<T_partials_return, 1, -1>>(
                mu_derivative.sum() * x_val);
      } else {
        partials<3>(ops_partials) = mu_derivative.transpose() * x_val;
      }
    }
    if (!is_constant_all<T_alpha>::value) {
      if (is_vector<T_alpha>::value) {
        partials<2>(ops_partials) = mu_derivative;
      } else {
        partials<2>(ops_partials)[0] = sum(mu_derivative);
      }
    }
    if (!is_constant_all<T_scale>::value) {
      if (is_vector<T_scale>::value) {
        Array<T_partials_return, -1, 1> y_scaled_sq = y_scaled * y_scaled;
        y_scaled_sq_sum = sum(y_scaled_sq);
        partials<4>(ops_partials) = (y_scaled_sq - 1) * inv_sigma;
      } else {
        y_scaled_sq_sum = sum(y_scaled * y_scaled);
        partials<4>(ops_partials)[0]
            = (y_scaled_sq_sum - N_instances)
              * forward_as<partials_return_t<T_sigma_ref>>(inv_sigma);
      }
    } else {
      y_scaled_sq_sum = sum(y_scaled * y_scaled);
    }
  } else {
    y_scaled_sq_sum = sum(y_scaled * y_scaled);
  }

  if (!isfinite(y_scaled_sq_sum)) {
    check_finite(function, "Vector of dependent variables", y_val_vec);
    check_finite(function, "Weight vector", beta_val_vec);
    check_finite(function, "Intercept", alpha_val_vec);
    // if all other checks passed, next will only fail if x is not finite
    check_finite(function, "Matrix of independent variables", y_scaled_sq_sum);
  }

  // Compute log probability.
  T_partials_return logp(0.0);
  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * N_instances;
  }
  if (include_summand<propto, T_scale>::value) {
    if (is_vector<T_scale>::value) {
      logp -= sum(log(sigma_val_vec));
    } else {
      logp -= N_instances
              * log(forward_as<partials_return_t<T_sigma_ref>>(sigma_val_vec));
    }
  }
  logp -= 0.5 * y_scaled_sq_sum;

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(x), decltype(alpha), decltype(beta), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_id_glm_lpdf>(y, x, alpha, beta, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_id_glm_lpdf, propto>(
          [](const auto&... nico_a) { return normal_id_glm_lpdf<propto>(nico_a...); }, y, x, alpha, beta, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(x), decltype(alpha), decltype(beta), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_id_glm_lpdf<propto>(nico_a...); }(y, x, alpha, beta, sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_x, typename T_alpha, typename T_beta,
          typename T_scale>
inline return_type_t<T_y, T_x, T_alpha, T_beta, T_scale> normal_id_glm_lpdf(
    const T_y& y, const T_x& x, const T_alpha& alpha, const T_beta& beta,
    const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_x, T_alpha, T_beta, T_scale> {
#endif

  return normal_id_glm_lpdf<false>(y, x, alpha, beta, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(x), decltype(alpha), decltype(beta), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_id_glm_lpdf>(y, x, alpha, beta, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_id_glm_lpdf, false>(
          [](const auto&... nico_a) { return normal_id_glm_lpdf(nico_a...); }, y, x, alpha, beta, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(x), decltype(alpha), decltype(beta), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_id_glm_lpdf(nico_a...); }(y, x, alpha, beta, sigma));
    } else {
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
