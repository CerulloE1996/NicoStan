#ifndef STAN_MATH_PRIM_PROB_MULTI_NORMAL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_MULTI_NORMAL_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <algorithm>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/eval.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <bool propto, typename T_y, typename T_loc, typename T_covar,
          require_any_not_vector_vt<is_stan_scalar, T_y, T_loc>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_covar>* = nullptr>
return_type_t<T_y, T_loc, T_covar> multi_normal_lpdf(const T_y& y,
                                                     const T_loc& mu,
                                                     const T_covar& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_normal_lpdf.hpp: observations more than min(50, chunk_size);
  ////  y, mu and Sigma plain buffers)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    const long total_elements = static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols());
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
            || ::nico::chunked_functions::runs_by_chunks(total_elements))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_normal_lpdf_by_chunks<propto>(y, mu, Sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
#endif

  using T_covar_elem = typename scalar_type<T_covar>::type;
  using T_return = return_type_t<T_y, T_loc, T_covar>;
  using T_partials_return = partials_return_t<T_y, T_loc, T_covar>;
  using matrix_partials_t
      = Eigen::Matrix<T_partials_return, -1, -1>;
  using vector_partials_t = Eigen::Matrix<T_partials_return, -1, 1>;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_Sigma_ref = ref_type_t<T_covar>;

  static const char* function = "multi_normal_lpdf";
  check_positive(function, "Covariance matrix rows", Sigma.rows());

  check_consistent_sizes_mvt(function, "y", y, "mu", mu);
  size_t number_of_y = size_mvt(y);
  size_t number_of_mu = size_mvt(mu);
  if (number_of_y == 0 || number_of_mu == 0) {
    return 0.0;
  }

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_Sigma_ref Sigma_ref = Sigma;
  vector_seq_view<T_y_ref> y_vec(y_ref);
  vector_seq_view<T_mu_ref> mu_vec(mu_ref);
  const size_t size_vec = max_size_mvt(y, mu);
  const int K = Sigma.rows();

  int size_y = y_vec[0].size();
  int size_mu = mu_vec[0].size();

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
                   "rows of covariance parameter", Sigma.rows());
  check_size_match(function, "Size of random variable", size_y,
                   "columns of covariance parameter", Sigma.cols());

  for (size_t i = 0; i < size_vec; i++) {
    check_finite(function, "Location parameter", mu_vec[i]);
    check_not_nan(function, "Random variable", y_vec[i]);
  }
  check_symmetric(function, "Covariance matrix", Sigma_ref);

  auto ldlt_Sigma = make_ldlt_factor(value_of(Sigma_ref));

  check_ldlt_factor(function, "LDLT_Factor of covariance parameter",
                    ldlt_Sigma);

  if (unlikely(size_y == 0)) {
    return T_return(0);
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, Sigma_ref);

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
          "auto-chunking: multi_normal_lpdf of more than min(50, chunk_size) observations whose operands cannot be "
          "read by chunks");
    }
#endif
    vector_partials_t half(size_vec);
    vector_partials_t y_val_minus_mu_val(size_vec);

    T_partials_return sum_lp_vec(0.0);
    for (size_t i = 0; i < size_vec; i++) {
      const auto& y_val = as_value_column_vector_or_scalar(y_vec[i]);
      const auto& mu_val = as_value_column_vector_or_scalar(mu_vec[i]);
      y_val_minus_mu_val = eval(y_val - mu_val);
      half = mdivide_left_ldlt(ldlt_Sigma, y_val_minus_mu_val);

      sum_lp_vec += dot_product(y_val_minus_mu_val, half);

      if (!is_constant_all<T_y>::value) {
        partials_vec<0>(ops_partials)[i] += -half;
      }
      if (!is_constant_all<T_loc>::value) {
        partials_vec<1>(ops_partials)[i] += half;
      }
      if (!is_constant<T_covar_elem>::value) {
        partials_vec<2>(ops_partials)[i] += 0.5 * half * half.transpose();
      }
    }

    logp += -0.5 * sum_lp_vec;

    // If the covariance is not autodiff, we can avoid computing a matrix
    // inverse
    if (is_constant<T_covar_elem>::value) {
      if (include_summand<propto>::value) {
        logp += -0.5 * log_determinant_ldlt(ldlt_Sigma) * size_vec;
      }
    } else {
      matrix_partials_t inv_Sigma
          = mdivide_left_ldlt(ldlt_Sigma, Eigen::Matrix<double, -1, -1>::Identity(K, K));

      logp += -0.5 * log_determinant_ldlt(ldlt_Sigma) * size_vec;

      partials<2>(ops_partials) += -0.5 * size_vec * inv_Sigma;
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_lpdf>(y, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_lpdf, propto>(
          [](const auto&... nico_a) { return multi_normal_lpdf<propto>(nico_a...); }, y, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_lpdf<propto>(nico_a...); }(y, mu, Sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <bool propto, typename T_y, typename T_loc, typename T_covar,
          require_all_vector_vt<is_stan_scalar, T_y, T_loc>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_covar>* = nullptr>
return_type_t<T_y, T_loc, T_covar> multi_normal_lpdf(const T_y& y,
                                                     const T_loc& mu,
                                                     const T_covar& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multi_normal_lpdf.hpp: observations more than min(50, chunk_size);
  ////  y, mu and Sigma plain buffers)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    const long total_elements = static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols());
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
            || ::nico::chunked_functions::runs_by_chunks(total_elements))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_normal_lpdf_by_chunks<propto>(y, mu, Sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
#endif

  using T_covar_elem = typename scalar_type<T_covar>::type;
  using T_return = return_type_t<T_y, T_loc, T_covar>;
  using T_partials_return = partials_return_t<T_y, T_loc, T_covar>;
  using matrix_partials_t
      = Eigen::Matrix<T_partials_return, -1, -1>;
  using vector_partials_t = Eigen::Matrix<T_partials_return, -1, 1>;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_Sigma_ref = ref_type_t<T_covar>;

  static const char* function = "multi_normal_lpdf";
  check_positive(function, "Covariance matrix rows", Sigma.rows());

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_Sigma_ref Sigma_ref = Sigma;

  decltype(auto) y_val = as_value_column_vector_or_scalar(y_ref);
  decltype(auto) mu_val = as_value_column_vector_or_scalar(mu_ref);

  const int size_y = y_ref.size();
  const int size_mu = mu_ref.size();
  const unsigned int K = Sigma.rows();

  check_finite(function, "Location parameter", mu_val);
  check_not_nan(function, "Random variable", y_val);

  check_size_match(function, "Size of random variable", size_y,
                   "size of location parameter", size_mu);
  check_size_match(function, "Size of random variable", size_y,
                   "rows of covariance parameter", Sigma.rows());
  check_size_match(function, "Size of random variable", size_y,
                   "columns of covariance parameter", Sigma.cols());

  check_symmetric(function, "Covariance matrix", Sigma_ref);

  auto ldlt_Sigma = make_ldlt_factor(value_of(Sigma_ref));
  check_ldlt_factor(function, "LDLT_Factor of covariance parameter",
                    ldlt_Sigma);

  if (unlikely(size_y == 0)) {
    return T_return(0);
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, Sigma_ref);

  T_partials_return logp(0);

  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * size_y;
  }

  if (include_summand<propto, T_y, T_loc, T_covar_elem>::value) {
#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
    //// (the block of before the one density design, left here unused; never defined, so never compiled)
    if constexpr (std::is_same<T_partials_return, double>::value) {
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && ::nico::auto_chunking::more_than_one_chunk()
          && !::nico::auto_chunking::inside_a_chunk()
          && size_y >= 1) {
        const Eigen::Index k_idx = static_cast<Eigen::Index>(K);
        const Eigen::Index n_k2 = is_constant<T_covar_elem>::value ? 0 : 2;
        double* const ws_buf = ::nico::auto_chunking::numbers_on_the_arena(
            n_k2 * k_idx * k_idx + 2 * k_idx);
        double* const diff_buf = ws_buf;
        double* const half_buf = diff_buf + k_idx;
        Eigen::Map<Eigen::Matrix<double, -1, 1>> diff_m(diff_buf, k_idx);
        Eigen::Map<Eigen::Matrix<double, -1, 1>> half_m(half_buf, k_idx);
        diff_m = y_val - mu_val;
        if constexpr (is_constant<T_covar_elem>::value) {
          half_m.noalias() = ldlt_Sigma.ldlt().solve(diff_m);
          if constexpr (include_summand<propto>::value) {
            logp += -0.5 * log_determinant_ldlt(ldlt_Sigma);
          }
        } else {
          double* const id_buf = half_buf + k_idx;
          double* const inv_sigma_buf = id_buf + k_idx * k_idx;
          Eigen::Map<Eigen::Matrix<double, -1, -1>> id_m(id_buf, k_idx, k_idx);
          Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_Sigma_m(
              inv_sigma_buf, k_idx, k_idx);
          inv_Sigma_m.setIdentity();
          inv_Sigma_m = ldlt_Sigma.ldlt().transpositionsP() * inv_Sigma_m;
          ldlt_Sigma.ldlt().matrixL().solveInPlace(inv_Sigma_m);
          {
            const auto vecD = ldlt_Sigma.ldlt().vectorD();
            const double tol = (std::numeric_limits<double>::min)();
            for (Eigen::Index i = 0; i < k_idx; i++) {
              const double di = vecD(i);
              if (std::abs(di) > tol) inv_Sigma_m.row(i) /= di;
              else inv_Sigma_m.row(i).setZero();
            }
          }
          ldlt_Sigma.ldlt().matrixL().transpose().solveInPlace(inv_Sigma_m);
          inv_Sigma_m = ldlt_Sigma.ldlt().transpositionsP().transpose() * inv_Sigma_m;
          half_m.noalias() = inv_Sigma_m * diff_m;
          logp += -0.5 * log_determinant_ldlt(ldlt_Sigma);
          id_m.noalias() = 0.5 * (half_m * half_m.transpose() - inv_Sigma_m);
          edge<2>(ops_partials).partials_ += id_m;
        }
        logp += -0.5 * diff_m.dot(half_m);
        if constexpr (!is_constant_all<T_y>::value) {
          partials<0>(ops_partials) -= half_m;
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          partials<1>(ops_partials) += half_m;
        }
        return ops_partials.build(logp);
      }
    }
#endif
    vector_partials_t half(size_y);
    vector_partials_t y_val_minus_mu_val = eval(y_val - mu_val);

    // If the covariance is not autodiff, we can avoid computing a matrix
    // inverse
    if (is_constant<T_covar_elem>::value) {
      half = mdivide_left_ldlt(ldlt_Sigma, y_val_minus_mu_val);

      if (include_summand<propto>::value) {
        logp += -0.5 * log_determinant_ldlt(ldlt_Sigma);
      }
    } else {
      matrix_partials_t inv_Sigma
          = mdivide_left_ldlt(ldlt_Sigma, Eigen::Matrix<double, -1, -1>::Identity(K, K));

      half.noalias() = inv_Sigma * y_val_minus_mu_val;

      logp += -0.5 * log_determinant_ldlt(ldlt_Sigma);

      edge<2>(ops_partials).partials_
          += 0.5 * (half * half.transpose() - inv_Sigma);
    }

    logp += -0.5 * dot_product(y_val_minus_mu_val, half);

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) += -half;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) += half;
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_lpdf>(y, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_lpdf, propto>(
          [](const auto&... nico_a) { return multi_normal_lpdf<propto>(nico_a...); }, y, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_lpdf<propto>(nico_a...); }(y, mu, Sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_covar>
inline return_type_t<T_y, T_loc, T_covar> multi_normal_lpdf(
    const T_y& y, const T_loc& mu, const T_covar& Sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_multivariate_operands<T_y, T_loc, T_covar>::value
                || (::nico::chunked_functions::is_plain_cutpoints<T_y>::value
                    && ::nico::chunked_functions::is_plain_cutpoints<T_loc>::value
                    && ::nico::chunked_functions::is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value)) {
    const long total_elements = static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols());
    if (size_mvt(y) > 0 && size_mvt(mu) > 0
        && (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size_mvt(y, mu)))
            || ::nico::chunked_functions::runs_by_chunks(total_elements))
        && ::nico::chunked_functions::columns_are_read_by_the_body(y)
        && ::nico::chunked_functions::columns_are_read_by_the_body(mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)) {
      return ::nico::chunked_functions::multi_normal_lpdf_by_chunks<false>(y, mu, Sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_covar> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multi_normal_lpdf",
      static_cast<long>((size_mvt(y) + size_mvt(mu)) * Sigma.rows() + Sigma.rows() * Sigma.cols()));
#endif

  return multi_normal_lpdf<false>(y, mu, Sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(Sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_lpdf>(y, mu, Sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_lpdf, false>(
          [](const auto&... nico_a) { return multi_normal_lpdf(nico_a...); }, y, mu, Sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(Sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_lpdf(nico_a...); }(y, mu, Sigma));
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
