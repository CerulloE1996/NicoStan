#ifndef STAN_MATH_PRIM_PROB_MULTI_NORMAL_CHOLESKY_LPDF_HPP
#define STAN_MATH_PRIM_PROB_MULTI_NORMAL_CHOLESKY_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_value_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/mdivide_right_tri.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the multivariate normal density for the given y, mu, and
 * a Cholesky factor L of the variance matrix.
 * Sigma = LL', a square, semi-positive definite matrix.
 *
 * This version of the function is vectorized on y and mu.
 *
 * Analytic expressions taken from
 * http://qwone.com/~jason/writing/multivariateNormal.pdf
 * written by Jason D. M. Rennie.
 *
 * @param y A scalar vector
 * @param mu The mean vector of the multivariate normal distribution.
 * @param L The Cholesky decomposition of a variance matrix
 * of the multivariate normal distribution
 * @return The log of the multivariate normal density.
 * @throw std::domain_error if LL' is not square, not symmetric,
 * or not semi-positive definite.
 * @tparam T_y Type of scalar.
 * @tparam T_loc Type of location.
 * @tparam T_covar Type of scale.
 */
template <bool propto, typename T_y, typename T_loc, typename T_covar,
          require_any_not_vector_vt<is_stan_scalar, T_y, T_loc>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_covar>* = nullptr>
return_type_t<T_y, T_loc, T_covar> multi_normal_cholesky_lpdf(
    const T_y& y, const T_loc& mu, const T_covar& L) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_normal_cholesky_lpdf.hpp: observations more than
  ////  min(50, chunk_size); y, mu and L plain buffers)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    const long total_elements = static_cast<long>((size_mvt(y) + size_mvt(mu)) * L.rows() + L.rows() * L.cols());
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
            || ::nico::chunked_functions::runs_by_chunks(total_elements))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(L)) {
      return ::nico::chunked_functions::multi_normal_cholesky_lpdf_by_chunks<propto>(y, mu, L);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_cholesky_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * L.rows() + L.rows() * L.cols()));
#endif

  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  using T_covar_elem = typename scalar_type<T_covar>::type;
  using T_return = return_type_t<T_y, T_loc, T_covar>;
  using T_partials_return = partials_return_t<T_y, T_loc, T_covar>;
  using matrix_partials_t
      = Eigen::Matrix<T_partials_return, -1, -1>;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_L_ref = ref_type_t<T_covar>;

  check_consistent_sizes_mvt(function, "y", y, "mu", mu);
  size_t number_of_y = size_mvt(y);
  size_t number_of_mu = size_mvt(mu);
  if (number_of_y == 0 || number_of_mu == 0) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_L_ref L_ref = L;
  vector_seq_view<T_y_ref> y_vec(y_ref);
  vector_seq_view<T_mu_ref> mu_vec(mu_ref);
  const size_t size_vec = max_size_mvt(y, mu);

  const int size_y = y_vec[0].size();
  const int size_mu = mu_vec[0].size();

  // check size consistency of all random variables y
  for (size_t i = 1, size_mvt_y = size_mvt(y); i < size_mvt_y; i++) {
    check_size_match(function,
                     "Size of one of the vectors of "
                     "the random variable",
                     y_vec[i].size(),
                     "Size of the first vector of the "
                     "random variable",
                     size_y);
  }
  // check size consistency of all means mu
  for (size_t i = 1, size_mvt_mu = size_mvt(mu); i < size_mvt_mu; i++) {
    check_size_match(function,
                     "Size of one of the vectors of "
                     "the location variable",
                     mu_vec[i].size(),
                     "Size of the first vector of the "
                     "location variable",
                     size_mu);
  }

  check_size_match(function, "Size of random variable", size_y,
                   "size of location parameter", size_mu);
  check_size_match(function, "Size of random variable", size_y,
                   "rows of covariance parameter", L.rows());
  check_size_match(function, "Size of random variable", size_y,
                   "columns of covariance parameter", L.cols());

  for (size_t i = 0; i < size_vec; i++) {
    check_finite(function, "Location parameter", mu_vec[i]);
    check_not_nan(function, "Random variable", y_vec[i]);
  }
  check_cholesky_factor(function, "Cholesky decomposition of a variance matrix",
                        L_ref);

  if (unlikely(size_y == 0)) {
    return T_return(0);
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, L_ref);

  T_partials_return logp(0);
  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * size_y * size_vec;
  }

  if (include_summand<propto, T_y, T_loc, T_covar_elem>::value) {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (NicoStan, 25 Nov: the old block of a fixed 32 observations, unused since agent 1's route above, is removed.
    ////  Observations more than min(50, chunk_size) during an evaluation that the route above did not take are a
    ////  named error, never Stan's whole-size body below, his rules B03 / G04. The copy of this file before the edits
    ////  is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(size_vec))) {
      throw std::domain_error(
          "auto-chunking: multi_normal_cholesky_lpdf of more than min(50, chunk_size) observations whose operands "
          "cannot be read by chunks");
    }
#endif
    Eigen::Matrix<T_partials_return, -1, -1>
        y_val_minus_mu_val(size_y, size_vec);

    for (size_t i = 0; i < size_vec; i++) {
      decltype(auto) y_val = as_value_column_vector_or_scalar(y_vec[i]);
      decltype(auto) mu_val = as_value_column_vector_or_scalar(mu_vec[i]);
      y_val_minus_mu_val.col(i) = y_val - mu_val;
    }

    matrix_partials_t half;
    matrix_partials_t scaled_diff;

    // If the covariance is not autodiff, we can avoid computing a matrix
    // inverse
    if (is_constant<T_covar_elem>::value) {
      matrix_partials_t L_val = value_of(L_ref);

      half = mdivide_left_tri<Eigen::Lower>(L_val, y_val_minus_mu_val)
                 .transpose();

      scaled_diff = mdivide_right_tri<Eigen::Lower>(half, L_val).transpose();

      if (include_summand<propto>::value) {
        logp -= sum(log(L_val.diagonal())) * size_vec;
      }
    } else {
      matrix_partials_t inv_L_val
          = mdivide_left_tri<Eigen::Lower>(value_of(L_ref));

      half = (inv_L_val.template triangularView<Eigen::Lower>()
              * y_val_minus_mu_val)
                 .transpose();

      scaled_diff = (half * inv_L_val.template triangularView<Eigen::Lower>())
                        .transpose();

      logp += sum(log(inv_L_val.diagonal())) * size_vec;
      partials<2>(ops_partials) -= size_vec * inv_L_val.transpose();

      for (size_t i = 0; i < size_vec; i++) {
        partials_vec<2>(ops_partials)[i] += scaled_diff.col(i) * half.row(i);
      }
    }

    logp -= 0.5 * sum(columns_dot_self(half));

    for (size_t i = 0; i < size_vec; i++) {
      if (!is_constant_all<T_y>::value) {
        partials_vec<0>(ops_partials)[i] -= scaled_diff.col(i);
      }
      if (!is_constant_all<T_loc>::value) {
        partials_vec<1>(ops_partials)[i] += scaled_diff.col(i);
      }
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(L)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf>(y, mu, L)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf, propto>(
          [](const auto&... nico_a) { return multi_normal_cholesky_lpdf<propto>(nico_a...); }, y, mu, L);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(L)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_cholesky_lpdf<propto>(nico_a...); }(y, mu, L));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/** \ingroup multivar_dists
 * The log of the multivariate normal density for the given y, mu, and
 * a Cholesky factor L of the variance matrix.
 * Sigma = LL', a square, semi-positive definite matrix.
 *
 * Analytic expressions taken from
 * http://qwone.com/~jason/writing/multivariateNormal.pdf
 * written by Jason D. M. Rennie.
 *
 * @param y A scalar vector
 * @param mu The mean vector of the multivariate normal distribution.
 * @param L The Cholesky decomposition of a variance matrix
 * of the multivariate normal distribution
 * @return The log of the multivariate normal density.
 * @throw std::domain_error if LL' is not square, not symmetric,
 * or not semi-positive definite.
 * @tparam T_y Type of scalar.
 * @tparam T_loc Type of location.
 * @tparam T_covar Type of scale.
 */
template <bool propto, typename T_y, typename T_loc, typename T_covar,
          require_all_vector_vt<is_stan_scalar, T_y, T_loc>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_covar>* = nullptr>
return_type_t<T_y, T_loc, T_covar> multi_normal_cholesky_lpdf(
    const T_y& y, const T_loc& mu, const T_covar& L) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_normal_cholesky_lpdf.hpp: observations more than
  ////  min(50, chunk_size); y, mu and L plain buffers)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    const long total_elements = static_cast<long>((size_mvt(y) + size_mvt(mu)) * L.rows() + L.rows() * L.cols());
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
            || ::nico::chunked_functions::runs_by_chunks(total_elements))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(L)) {
      return ::nico::chunked_functions::multi_normal_cholesky_lpdf_by_chunks<propto>(y, mu, L);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_cholesky_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * L.rows() + L.rows() * L.cols()));
#endif

  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  using T_covar_elem = typename scalar_type<T_covar>::type;
  using T_return = return_type_t<T_y, T_loc, T_covar>;
  using T_partials_return = partials_return_t<T_y, T_loc, T_covar>;
  using matrix_partials_t
      = Eigen::Matrix<T_partials_return, -1, -1>;
  using vector_partials_t = Eigen::Matrix<T_partials_return, -1, 1>;
  using row_vector_partials_t
      = Eigen::Matrix<T_partials_return, 1, -1>;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_L_ref = ref_type_t<T_covar>;

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_L_ref L_ref = L;
  decltype(auto) y_val = as_value_column_vector_or_scalar(y_ref);
  decltype(auto) mu_val = as_value_column_vector_or_scalar(mu_ref);

  const int size_y = y_ref.size();
  const int size_mu = mu_ref.size();

  check_size_match(function, "Size of random variable", size_y,
                   "size of location parameter", size_mu);
  check_size_match(function, "Size of random variable", size_y,
                   "rows of covariance parameter", L.rows());
  check_size_match(function, "Size of random variable", size_y,
                   "columns of covariance parameter", L.cols());

  check_finite(function, "Location parameter", mu_val);
  check_not_nan(function, "Random variable", y_val);

  if (unlikely(size_y == 0)) {
    return T_return(0);
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, L_ref);

  T_partials_return logp(0);
  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * size_y;
  }

  if (include_summand<propto, T_y, T_loc, T_covar_elem>::value) {
#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
    //// (the block of before the one density design, left here unused; never defined, so never compiled)
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()
        && !::nico::auto_chunking::inside_a_chunk()
        && size_y >= 1) {
      const Eigen::Index K = static_cast<Eigen::Index>(size_y);
      const Eigen::Index n_k2 = is_constant<T_covar_elem>::value ? 1 : 2;
      double* const ws_buf = ::nico::auto_chunking::numbers_on_the_arena(
          n_k2 * K * K + 3 * K);
      double* const L_buf = ws_buf;
      double* const diff_buf = L_buf + n_k2 * K * K;
      double* const half_buf = diff_buf + K;
      double* const scaled_buf = half_buf + K;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> L_m(L_buf, K, K);
      L_m = value_of(L_ref);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> diff_m(diff_buf, K);
      {
        const auto& y_val = value_of(y_ref);
        const auto& mu_val = value_of(mu_ref);
        for (Eigen::Index k = 0; k < K; k++) {
          diff_m(k) = y_val.coeff(k) - mu_val.coeff(k);
        }
      }
      Eigen::Map<Eigen::Matrix<double, -1, 1>> half_m(half_buf, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> scaled_m(scaled_buf, K);

      constexpr bool need_y = !is_constant_all<T_y>::value;
      constexpr bool need_mu = !is_constant_all<T_loc>::value;

      if constexpr (is_constant<T_covar_elem>::value) {
        half_m.noalias() = L_m.triangularView<Eigen::Lower>().solve(diff_m);
        if constexpr (include_summand<propto>::value) {
          double sum_log_diag = 0.0;
          for (Eigen::Index k = 0; k < K; k++) {
            sum_log_diag += std::log(L_m(k, k));
          }
          logp -= sum_log_diag;
        }
        if constexpr (need_y || need_mu) {
          scaled_m.noalias()
              = L_m.transpose().triangularView<Eigen::Upper>().solve(half_m);
        }
      } else {
        double* const inv_L_buf = L_buf + K * K;
        Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_L_m(inv_L_buf, K, K);
        inv_L_m.setIdentity();
        L_m.triangularView<Eigen::Lower>().solveInPlace(inv_L_m);
        half_m.noalias() = inv_L_m.triangularView<Eigen::Lower>() * diff_m;
        scaled_m.noalias()
            = inv_L_m.transpose().triangularView<Eigen::Upper>() * half_m;
        double sum_log_inv_diag = 0.0;
        for (Eigen::Index k = 0; k < K; k++) {
          sum_log_inv_diag += std::log(inv_L_m(k, k));
        }
        logp += sum_log_inv_diag;
        edge<2>(ops_partials).partials_
            += scaled_m * half_m.transpose() - inv_L_m.transpose();
      }

      logp -= 0.5 * half_m.squaredNorm();
      if constexpr (need_y) {
        for (Eigen::Index k = 0; k < K; k++) {
          partials<0>(ops_partials)[k] -= scaled_m(k);
        }
      }
      if constexpr (need_mu) {
        for (Eigen::Index k = 0; k < K; k++) {
          partials<1>(ops_partials)[k] += scaled_m(k);
        }
      }
      return ops_partials.build(logp);
    }
#endif
    row_vector_partials_t half;
    vector_partials_t scaled_diff;
    vector_partials_t y_val_minus_mu_val = y_val - mu_val;

    // If the covariance is not autodiff, we can avoid computing a matrix
    // inverse
    if (is_constant<T_covar_elem>::value) {
      matrix_partials_t L_val = value_of(L_ref);

      half = mdivide_left_tri<Eigen::Lower>(L_val, y_val_minus_mu_val)
                 .transpose();

      scaled_diff = mdivide_right_tri<Eigen::Lower>(half, L_val).transpose();

      if (include_summand<propto>::value) {
        logp -= sum(log(L_val.diagonal()));
      }
    } else {
      matrix_partials_t inv_L_val
          = mdivide_left_tri<Eigen::Lower>(value_of(L_ref));

      half = (inv_L_val.template triangularView<Eigen::Lower>()
              * y_val_minus_mu_val.template cast<T_partials_return>())
                 .transpose();

      scaled_diff = (half * inv_L_val.template triangularView<Eigen::Lower>())
                        .transpose();

      logp += sum(log(inv_L_val.diagonal()));
      edge<2>(ops_partials).partials_
          += scaled_diff * half - inv_L_val.transpose();
    }

    logp -= 0.5 * sum(dot_self(half));

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) -= scaled_diff;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) += scaled_diff;
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(L)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf>(y, mu, L)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf, propto>(
          [](const auto&... nico_a) { return multi_normal_cholesky_lpdf<propto>(nico_a...); }, y, mu, L);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(L)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_cholesky_lpdf<propto>(nico_a...); }(y, mu, L));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_covar>
inline return_type_t<T_y, T_loc, T_covar> multi_normal_cholesky_lpdf(
    const T_y& y, const T_loc& mu, const T_covar& L) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    const long total_elements = static_cast<long>((size_mvt(y) + size_mvt(mu)) * L.rows() + L.rows() * L.cols());
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
            || ::nico::chunked_functions::runs_by_chunks(total_elements))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(L)) {
      return ::nico::chunked_functions::multi_normal_cholesky_lpdf_by_chunks<false>(y, mu, L);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_cholesky_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * L.rows() + L.rows() * L.cols()));
#endif

  return multi_normal_cholesky_lpdf<false>(y, mu, L);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(L)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf>(y, mu, L)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf, false>(
          [](const auto&... nico_a) { return multi_normal_cholesky_lpdf(nico_a...); }, y, mu, L);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(L)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_cholesky_lpdf(nico_a...); }(y, mu, L));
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
