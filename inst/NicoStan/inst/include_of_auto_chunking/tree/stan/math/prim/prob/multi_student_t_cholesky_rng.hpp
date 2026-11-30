#ifndef STAN_MATH_PRIM_PROB_MULTI_STUDENT_T_CHOLESKY_RNG_HPP
#define STAN_MATH_PRIM_PROB_MULTI_STUDENT_T_CHOLESKY_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/prob/inv_gamma_rng.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_student_t_cholesky_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Return a multivariate student-t random variate with the given degrees of
 * freedom location and Cholesky factor the scale matrix
 * using the specified random number generator.
 *
 * mu can be either an Eigen::Matrix<double, -1, 1>, an Eigen::Matrix<double, 1, -1>, or a std::vector
 * of either of those types.
 *
 * @tparam t_loc Type of location parameter
 * @tparam rng type of pseudo-random number generator
 * @param nu a scalar indicating the degrees of freedom parameter
 * @param mu An Eigen::Matrix<double, -1, 1>, Eigen::Matrix<double, 1, -1>, or std::vector
 *    of location values for the multivariate student t
 * @param L cholesky factor of the scale matrix
 * @param rng random number generator
 * @return eigen vector of multivariate student t random variates
 *    with the given nu, mu, L
 * @throw std::domain_error if L is not a Cholesky factor, any value in mu is
 *    not finite, nu is not positive, or nu is NaN
 * @throw std::invalid_argument if the length of (each) mu is not equal to the
 *    number of rows and columns in L
 */
template <typename T_loc, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (one location vector: its K draws given as a view of them in the storage made once,
////  functions/multi_student_t_cholesky_rng.hpp; an array of location vectors as Stan, behind the named stop)
inline std::conditional_t<
    ::nico::chunked_functions::is_an_eigen_of_draws<
        typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>::value,
    ::nico::chunked_functions::result_of_an_rng_t<typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>,
    typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>
#else
inline typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type
#endif
multi_student_t_cholesky_rng(double nu, const T_loc& mu,
                             const Eigen::Matrix<double, -1, -1>& L, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<
                    typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>::value) {
    return ::nico::chunked_functions::multi_student_t_cholesky_rng_into_storage_made_once(nu, mu, L, rng);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "multi_student_t_cholesky_rng", static_cast<long>(size_mvt(mu)) * static_cast<long>(L.rows()));
  auto nico_body_of_the_call = [&]() -> typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type {
#endif

  using boost::normal_distribution;
  using boost::variate_generator;
  using boost::random::gamma_distribution;

  static constexpr const char* function = "multi_student_t_cholesky_rng";
  check_not_nan(function, "Degrees of freedom parameter", nu);
  check_positive(function, "Degrees of freedom parameter", nu);
  check_positive(function, "Scale matrix rows", L.rows());
  vector_seq_view<T_loc> mu_vec(mu);

  size_t N = size_mvt(mu);
  for (size_t i = 1; i < N; i++) {
    check_size_match(function,
                     "Size of one of the vectors of "
                     "the location variable",
                     mu_vec[i].size(),
                     "Size of the first vector of the "
                     "location variable",
                     mu_vec[i - 1].size());
  }

  check_size_match(function, "Size of random variable", mu_vec[0].size(),
                   "rows of scale parameter", L.rows());

  for (size_t i = 0; i < N; i++) {
    check_finite(function, "Location parameter", mu_vec[i]);
  }
  const auto& L_ref = to_ref(L);
  check_cholesky_factor(function, "L matrix", L_ref);

  StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc> output(N);

  variate_generator<RNG&, normal_distribution<> > std_normal_rng(
      rng, normal_distribution<>(0, 1));

  double w = inv_gamma_rng(nu / 2, nu / 2, rng);
  for (size_t n = 0; n < N; ++n) {
    Eigen::Matrix<double, -1, 1> z(L.cols());
    for (int i = 0; i < L.cols(); i++) {
      z(i) = std_normal_rng();
    }
    z *= std::sqrt(w);
    output[n] = as_column_vector_or_scalar(mu_vec[n]) + L * z;
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(nu), decltype(mu), decltype(L), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_student_t_cholesky_rng>(nu, mu, L, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_student_t_cholesky_rng, false>(
          [](const auto&... nico_a) { return multi_student_t_cholesky_rng(nico_a...); }, nu, mu, L, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(nu), decltype(mu), decltype(L), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_student_t_cholesky_rng(nico_a...); }(nu, mu, L, rng));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
