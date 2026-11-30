#ifndef STAN_MATH_PRIM_PROB_MATRIX_NORMAL_PREC_RNG_HPP
#define STAN_MATH_PRIM_PROB_MATRIX_NORMAL_PREC_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_normal_prec_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Sample from the the matrix normal distribution for the given Mu,
 * Sigma and D where Sigma and D are given as precision matrices, not
 * covariance matrices.
 *
 * @param Mu The mean matrix.
 * @param Sigma The mxm inverse covariance matrix (i.e., the precision
 * matrix) of the rows of y.
 * @param D The nxn inverse covariance matrix (i.e., the precision
 * matrix) of the columns of y.
 * @param rng Pseudo-random number generator.
 * @return A sample from the distribution, of type Matrix<double,
 * -1, -1>.
 * @throw std::invalid_argument if Sigma or D are not square.
 * @throw std::domain_error if Sigma or D are not symmetric, not
 * semi-positive definite, or if they contain infinities or NaNs.
 * @tparam RNG Type of pseudo-random number generator.
 */
template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (its m x n draws given as a view of them in the storage made once: functions/matrix_normal_prec_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, -1>> matrix_normal_prec_rng(const Eigen::Matrix<double, -1, -1> &Mu,
#else
inline Eigen::Matrix<double, -1, -1> matrix_normal_prec_rng(const Eigen::Matrix<double, -1, -1> &Mu,
#endif
                                              const Eigen::Matrix<double, -1, -1> &Sigma,
                                              const Eigen::Matrix<double, -1, -1> &D,
                                              RNG &rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, -1>>::value) {
    return ::nico::chunked_functions::matrix_normal_prec_rng_into_storage_made_once(Mu, Sigma, D, rng);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_normal_prec_rng", static_cast<long>(Mu.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif

  using boost::normal_distribution;
  using boost::variate_generator;
  static constexpr const char *function = "matrix_normal_prec_rng";
  check_positive(function, "Sigma rows", Sigma.rows());
  check_finite(function, "Sigma", Sigma);
  check_symmetric(function, "Sigma", Sigma);
  check_positive(function, "D rows", D.rows());
  check_finite(function, "D", D);
  check_symmetric(function, "D", D);
  check_size_match(function, "Rows of location parameter", Mu.rows(),
                   "Rows of Sigma", Sigma.rows());
  check_size_match(function, "Columns of location parameter", Mu.cols(),
                   "Rows of D", D.rows());
  check_finite(function, "Location parameter", Mu);

  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> Sigma_ldlt(Sigma);
  // Sigma = PS^T LS DS LS^T PS
  // PS a permutation matrix.
  // LS lower triangular with unit diagonal.
  // DS diagonal.
  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> D_ldlt(D);
  // D = PD^T LD DD LD^T PD

  check_pos_semidefinite(function, "Sigma", Sigma_ldlt);
  check_pos_semidefinite(function, "D", D_ldlt);

  // If
  // C ~ N[0, I, I]
  // Then
  // A C B ~ N[0, A A^T, B^T B]
  // So to get
  // Y - Mu ~ N[0, Sigma^(-1), D^(-1)]
  // We need to do
  // Y - Mu = Q^T^(-1) C R^(-1)
  // Where Q^T^(-1) and R^(-1) are such that
  // Q^(-1) Q^(-1)^T = Sigma^(-1)
  // R^(-1)^T R^(-1) = D^(-1)
  // We choose:
  // Q^(-1)^T = PS^T LS^T^(-1) sqrt[DS]^(-1)
  // R^(-1) = sqrt[DD]^(-1) LD^(-1) PD
  // And therefore
  // Y - Mu = (PS^T LS^T^(-1) sqrt[DS]^(-1)) C (sqrt[DD]^(-1) LD^(-1) PD)

  int m = Sigma.rows();
  int n = D.rows();

  variate_generator<RNG &, normal_distribution<>> std_normal_rng(
      rng, normal_distribution<>(0, 1));

  // X = sqrt[DS]^(-1) C sqrt[DD]^(-1)
  // X ~ N[0, DS, DD]
  Eigen::Matrix<double, -1, -1> X(m, n);
  Eigen::Matrix<double, -1, 1> row_stddev
      = Sigma_ldlt.vectorD().array().inverse().sqrt().matrix();
  Eigen::Matrix<double, -1, 1> col_stddev
      = D_ldlt.vectorD().array().inverse().sqrt().matrix();
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      double stddev = row_stddev(row) * col_stddev(col);
      // C(row, col) = std_normal_rng();
      X(row, col) = stddev * std_normal_rng();
    }
  }

  // Y - Mu = PS^T (LS^T^(-1) X LD^(-1)) PD
  // Y' = LS^T^(-1) X LD^(-1)
  // Y' = LS^T.solve(X) LD^(-1)
  // Y' = (LD^(-1)^T (LS^T.solve(X))^T)^T
  // Y' = (LD^T.solve((LS^T.solve(X))^T))^T
  // Y = Mu + PS^T Y' PD
  Eigen::Matrix<double, -1, -1> Y = Mu
                      + (Sigma_ldlt.transpositionsP().transpose()
                         * (D_ldlt.matrixU().solve(
                                (Sigma_ldlt.matrixU().solve(X)).transpose()))
                               .transpose()
                         * D_ldlt.transpositionsP());

  return Y;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(Mu), decltype(Sigma), decltype(D), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_normal_prec_rng>(Mu, Sigma, D, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_normal_prec_rng, false>(
          [](const auto&... nico_a) { return matrix_normal_prec_rng(nico_a...); }, Mu, Sigma, D, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(Mu), decltype(Sigma), decltype(D), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_normal_prec_rng(nico_a...); }(Mu, Sigma, D, rng));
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
