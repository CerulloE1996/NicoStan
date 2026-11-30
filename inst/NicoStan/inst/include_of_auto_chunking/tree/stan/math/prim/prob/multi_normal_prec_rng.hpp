#ifndef STAN_MATH_PRIM_PROB_MULTI_NORMAL_PREC_RNG_HPP
#define STAN_MATH_PRIM_PROB_MULTI_NORMAL_PREC_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_prec_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Return a multivariate normal random variate with the given location
 * and precision using the specified random number generator.
 *
 * mu can be either an Eigen::Matrix<double, -1, 1>, an Eigen::Matrix<double, 1, -1>, or a
 * std::vector of either of those types.
 *
 * @tparam T_loc Type of location parameter
 * @tparam RNG Type of pseudo-random number generator
 * @param mu (Sequence of) location parameter(s)
 * @param S Precision matrix
 * @param rng random number generator
 * @throw std::domain_error if S is not positive definite, or
 * std::invalid_argument if the length of (each) mu is not equal to
 * the number of rows and columns in S
 */
template <typename T_loc, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (one location vector: its K draws given as a view of them in the storage made once,
////  functions/multi_normal_prec_rng.hpp; an array of location vectors as Stan, behind the named stop)
inline std::conditional_t<
    ::nico::chunked_functions::is_an_eigen_of_draws<
        typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>::value,
    ::nico::chunked_functions::result_of_an_rng_t<typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>,
    typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>
#else
inline typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type
#endif
multi_normal_prec_rng(const T_loc &mu, const Eigen::Matrix<double, -1, -1> &S, RNG &rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<
                    typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type>::value) {
    return ::nico::chunked_functions::multi_normal_prec_rng_into_storage_made_once(mu, S, rng);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "multi_normal_prec_rng", static_cast<long>(vector_seq_view<T_loc>(mu).size()) * static_cast<long>(S.rows()));
  auto nico_body_of_the_call = [&]() -> typename StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc>::type {
#endif

  using boost::normal_distribution;
  using boost::variate_generator;
  static constexpr const char *function = "multi_normal_prec_rng";
  check_positive(function, "Precision matrix rows", S.rows());

  vector_seq_view<T_loc> mu_vec(mu);
  check_positive(function, "number of location parameter vectors",
                 mu_vec.size());
  size_t size_mu = mu_vec[0].size();

  size_t N = mu_vec.size();

  for (size_t i = 1; i < N; i++) {
    check_size_match(function,
                     "Size of one of the vectors of "
                     "the location variable",
                     mu_vec[i].size(),
                     "Size of the first vector of the "
                     "location variable",
                     size_mu);
  }
  check_size_match(function, "Rows of location parameter", size_mu, "Rows of S",
                   S.rows());

  for (size_t i = 0; i < N; i++) {
    check_finite(function, "Location parameter", mu_vec[i]);
  }
  const auto &S_ref = to_ref(S);
  check_finite(function, "Precision matrix", S_ref);
  check_symmetric(function, "Precision matrix", S_ref);
  Eigen::LLT<Eigen::Matrix<double, -1, -1>> llt_of_S = S_ref.llt();
  check_pos_definite(function, "precision matrix argument", llt_of_S);

  StdVectorBuilder<true, Eigen::Matrix<double, -1, 1>, T_loc> output(N);

  variate_generator<RNG &, normal_distribution<>> std_normal_rng(
      rng, normal_distribution<>(0, 1));

  for (size_t n = 0; n < N; ++n) {
    Eigen::Matrix<double, -1, 1> z(S.cols());
    for (int i = 0; i < S.cols(); i++) {
      z(i) = std_normal_rng();
    }

    output[n]
        = as_column_vector_or_scalar(mu_vec[n]) + llt_of_S.matrixU().solve(z);
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(mu), decltype(S), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_prec_rng>(mu, S, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multi_normal_prec_rng, false>(
          [](const auto&... nico_a) { return multi_normal_prec_rng(nico_a...); }, mu, S, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(mu), decltype(S), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multi_normal_prec_rng(nico_a...); }(mu, S, rng));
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
