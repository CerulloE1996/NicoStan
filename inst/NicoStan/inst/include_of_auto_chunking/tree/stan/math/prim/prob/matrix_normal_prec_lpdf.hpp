#ifndef STAN_MATH_PRIM_PROB_MATRIX_NORMAL_PREC_LPDF_HPP
#define STAN_MATH_PRIM_PROB_MATRIX_NORMAL_PREC_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_normal_prec_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/trace_gen_quad_form.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the matrix normal density for the given y, mu, Sigma and D
 * where Sigma and D are given as precision matrices, not covariance matrices.
 *
 * @tparam T_y type of scalar
 * @tparam T_Mu type of location
 * @tparam T_Sigma type of Sigma
 * @tparam T_D type of D
 *
 * @param y An mxn matrix.
 * @param Mu The mean matrix.
 * @param Sigma The mxm inverse covariance matrix (i.e., the precision matrix)
 * of the rows of y.
 * @param D The nxn inverse covariance matrix (i.e., the precision matrix) of
 * the columns of y.
 * @return The log of the matrix normal density.
 * @throw std::domain_error if Sigma or D are not square, not symmetric,
 * or not semi-positive definite.
 */
template <bool propto, typename T_y, typename T_Mu, typename T_Sigma,
          typename T_D,
          require_all_matrix_t<T_y, T_Mu, T_Sigma, T_D>* = nullptr>
return_type_t<T_y, T_Mu, T_Sigma, T_D> matrix_normal_prec_lpdf(
    const T_y& y, const T_Mu& Mu, const T_Sigma& Sigma, const T_D& D) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/matrix_normal_prec_lpdf.hpp, agent 103: y's, Sigma's or D's elements
  ////  more than min(50, chunk_size); each operand a plain matrix of vars or of numbers)
  if constexpr ((std::is_same<std::decay_t<T_y>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_Mu>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<std::decay_t<T_Mu>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T_Mu>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T_Mu>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_Sigma>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<std::decay_t<T_Sigma>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T_Sigma>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T_Sigma>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T_D>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<std::decay_t<T_D>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T_D>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T_D>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && !is_constant_all<T_y, T_Mu, T_Sigma, T_D>::value) {
    if (::nico::chunked_functions::runs_by_chunks(
            std::max(static_cast<long>(y.size()), std::max(static_cast<long>(Sigma.size()), static_cast<long>(D.size()))))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(y)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Mu)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(Sigma)
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(D)) {
      return ::nico::chunked_functions::matrix_normal_prec_lpdf_by_chunks<propto>(y, Mu, Sigma, D);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_Mu, T_Sigma, T_D> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_normal_prec_lpdf", std::max(::nico::chunked_functions::elements_of_an_operand(y), std::max(::nico::chunked_functions::elements_of_an_operand(Sigma), ::nico::chunked_functions::elements_of_an_operand(D))));
#endif

  static constexpr const char* function = "matrix_normal_prec_lpdf";
  check_positive(function, "Sigma rows", Sigma.rows());
  check_finite(function, "Sigma", Sigma);
  check_symmetric(function, "Sigma", Sigma);

  auto ldlt_Sigma = make_ldlt_factor(Sigma);
  check_ldlt_factor(function, "LDLT_Factor of Sigma", ldlt_Sigma);
  check_positive(function, "D rows", D.rows());
  check_finite(function, "D", D);
  check_symmetric(function, "D", D);

  auto ldlt_D = make_ldlt_factor(D);
  check_ldlt_factor(function, "LDLT_Factor of D", ldlt_D);
  check_size_match(function, "Rows of random variable", y.rows(),
                   "Rows of location parameter", Mu.rows());
  check_size_match(function, "Columns of random variable", y.cols(),
                   "Columns of location parameter", Mu.cols());
  check_size_match(function, "Rows of random variable", y.rows(),
                   "Rows of Sigma", Sigma.rows());
  check_size_match(function, "Columns of random variable", y.cols(),
                   "Rows of D", D.rows());
  check_finite(function, "Location parameter", Mu);
  check_finite(function, "Random variable", y);

  return_type_t<T_y, T_Mu, T_Sigma, T_D> lp(0.0);

  if (include_summand<propto>::value) {
    lp += NEG_LOG_SQRT_TWO_PI * y.cols() * y.rows();
  }

  if (include_summand<propto, T_Sigma>::value) {
    lp += log_determinant_ldlt(ldlt_Sigma) * (0.5 * y.rows());
  }

  if (include_summand<propto, T_D>::value) {
    lp += log_determinant_ldlt(ldlt_D) * (0.5 * y.cols());
  }

  if (include_summand<propto, T_y, T_Mu, T_Sigma, T_D>::value) {
    lp -= 0.5 * trace_gen_quad_form(D, Sigma, subtract(y, Mu));
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(Mu), decltype(Sigma), decltype(D)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_normal_prec_lpdf>(y, Mu, Sigma, D)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_normal_prec_lpdf, propto>(
          [](const auto&... nico_a) { return matrix_normal_prec_lpdf<propto>(nico_a...); }, y, Mu, Sigma, D);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(Mu), decltype(Sigma), decltype(D)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_normal_prec_lpdf<propto>(nico_a...); }(y, Mu, Sigma, D));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_Mu, typename T_Sigma, typename T_D,
          require_all_matrix_t<T_y, T_Mu, T_Sigma, T_D>* = nullptr>
return_type_t<T_y, T_Mu, T_Sigma, T_D> matrix_normal_prec_lpdf(
    const T_y& y, const T_Mu& Mu, const T_Sigma& Sigma, const T_D& D) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 103: above min(50, chunk_size) straight to the overload that holds the chunked route, with its own types)
  if (::nico::chunked_functions::runs_by_chunks(
          std::max(static_cast<long>(y.size()), std::max(static_cast<long>(Sigma.size()), static_cast<long>(D.size()))))) {
    return matrix_normal_prec_lpdf<false>(y, Mu, Sigma, D);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_Mu, T_Sigma, T_D> {
#endif

  return matrix_normal_prec_lpdf<false>(y, Mu, Sigma, D);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(Mu), decltype(Sigma), decltype(D)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_normal_prec_lpdf>(y, Mu, Sigma, D)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_normal_prec_lpdf, false>(
          [](const auto&... nico_a) { return matrix_normal_prec_lpdf(nico_a...); }, y, Mu, Sigma, D);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(Mu), decltype(Sigma), decltype(D)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_normal_prec_lpdf(nico_a...); }(y, Mu, Sigma, D));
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
