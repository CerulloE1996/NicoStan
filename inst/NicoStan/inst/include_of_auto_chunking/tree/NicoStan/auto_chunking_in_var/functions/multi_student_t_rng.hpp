#pragma once
//// multi_student_t_rng (agent 104, 25 Nov), into the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp):
//// Stan's own body of stan/math/prim/prob/multi_student_t_rng.hpp (stock ~/.bridgestan/bridgestan-2.6.2 lines 40-104),
//// its checks in its order and its draws in its order from the same generator (the normal generator made first, then
//// w from inv_gamma_rng, then for each location n its K normals, z *= sqrt(w), output[n] = mu_n + L z, as stock).
//// - One location vector: the K results are one block, given as a view (eigen_of_draws_in_storage_made_once).
//// - An array of N location vectors: the N results are the N columns of eigen_columns_of_draws_in_storage_made_once,
////   the array, its N Eigen headers and their numbers all in the storage made once, given by reference as a view.
//// The K x K factor of S is its own block of the storage made once: S copied into it and Eigen's own in-place
//// routine run on it, the one S_ref.llt() runs (Eigen/src/Cholesky/LLT.h, llt_inplace<double, Lower>::blocked), so no
//// Eigen::LLT (which holds its own K x K copy) is made; the check is check_pos_definite(LLT)'s own condition and message
//// (stan/math/prim/err/check_pos_definite.hpp:83-89) on that factor. The K normals z are one block of the storage made
//// once, written again for each location (stock makes a new z of K for each). output[n] = mu_n + L z of stock is
//// written out.noalias() = L z, then out += mu_n: the product is the same Eigen kernel stock's temporary used
//// (llt.matrixL() is the factor's lower triangular view), and the one addition per element is the same (a + b = b + a).
//// Copied from functions/multi_normal_rng.hpp and functions/multi_student_t_cholesky_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/prob/inv_gamma_rng.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (Stan's own body, its N results written by write_the_result(n, L z) into the storage made once)
template <typename T_loc, class RNG, typename Write>
inline void multi_student_t_rng_draws_into_storage_made_once(const double nu,
                                                            const T_loc& mu,
                                                            const Eigen::Matrix<double, -1, -1>& S,
                                                            RNG& rng,
                                                            const Write& write_the_result) {

      using boost::normal_distribution;
      using boost::variate_generator;
      static constexpr const char* function = "multi_student_t_rng";
      stan::math::check_not_nan(function, "Degrees of freedom parameter", nu);
      stan::math::check_positive(function, "Degrees of freedom parameter", nu);
      stan::math::check_positive(function, "Covariance matrix rows", S.rows());
      stan::vector_seq_view<T_loc> mu_vec{mu};
      const std::size_t size_mu = mu_vec[0].size();
      const std::size_t N = stan::math::size_mvt(mu);
      for (std::size_t i = 1; i < N; i++) {
            stan::math::check_size_match(function,
                                         "Size of one of the vectors of "
                                         "the location variable",
                                         mu_vec[i].size(),
                                         "Size of the first vector of the "
                                         "location variable",
                                         size_mu);
      }
      stan::math::check_size_match(function, "Size of random variable", size_mu, "rows of scale parameter", S.rows());
      for (std::size_t i = 0; i < N; i++) {
            stan::math::check_finite(function, "Location parameter", mu_vec[i]);
      }
      const auto& S_ref = stan::math::to_ref(S);
      stan::math::check_not_nan(function, "Covariance matrix", S_ref);
      stan::math::check_symmetric(function, "Covariance matrix", S_ref);
      //// (llt_of_S = S_ref.llt(); check_pos_definite(function, "covariance matrix argument", llt_of_S))
      Eigen::Map<Eigen::Matrix<double, -1, -1>> factor_of_S
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(S.rows(), S.cols());
      factor_of_S = S_ref;
      const bool factor_of_S_succeeded = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(factor_of_S) == -1;
      if (!factor_of_S_succeeded || !(factor_of_S.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error(function, "Matrix", " is not positive definite", "covariance matrix argument");
      }
      variate_generator<RNG&, normal_distribution<> > std_normal_rng{rng, normal_distribution<>(0, 1)};
      const double w = stan::math::inv_gamma_rng(nu / 2, nu / 2, rng);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> z
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(S.cols(), 1);
      for (std::size_t n = 0; n < N; ++n) {
            for (int i = 0; i < S.cols(); i++) {
                  z(i) = std_normal_rng();
            }
            z *= std::sqrt(w);
            write_the_result(n, mu_vec[n], factor_of_S, z);
      }

}

//// (one location vector: its K draws as a view of one block)
template <typename T_loc, class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, 1>> multi_student_t_rng_into_storage_made_once(
    const double nu, const T_loc& mu, const Eigen::Matrix<double, -1, -1>& S, RNG& rng) {

      Eigen::Map<Eigen::Matrix<double, -1, 1>> output
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(S.rows() > 0 ? S.rows() : 1, 1);
      double* const first = output.data();
      multi_student_t_rng_draws_into_storage_made_once(
          nu, mu, S, rng, [&](const std::size_t, const auto& mu_n, const auto& factor_of_S, const auto& z) {
                Eigen::Map<Eigen::Matrix<double, -1, 1>> out(first, factor_of_S.rows());
                out.noalias() = factor_of_S.template triangularView<Eigen::Lower>() * z;
                out += stan::math::as_column_vector_or_scalar(mu_n);
          });
      return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(first, S.rows());

}

//// (an array of N location vectors: the N results as the columns of one view, all in the storage made once)
template <typename Column, typename T_loc, class RNG>
inline const std::vector<Column>& multi_student_t_rng_of_an_array_into_storage_made_once(
    const double nu, const T_loc& mu, const Eigen::Matrix<double, -1, -1>& S, RNG& rng) {

      const eigen_columns_of_draws_in_storage_made_once<Column> output(stan::math::size_mvt(mu), S.rows());
      multi_student_t_rng_draws_into_storage_made_once(
          nu, mu, S, rng, [&](const std::size_t n, const auto& mu_n, const auto& factor_of_S, const auto& z) {
                Eigen::Map<Column> out = output.columns(n);
                out.noalias() = factor_of_S.template triangularView<Eigen::Lower>() * z;
                out += stan::math::as_column_vector_or_scalar(mu_n);
          });
      return output.view();

}

}  // namespace chunked_functions
}  // namespace nico
