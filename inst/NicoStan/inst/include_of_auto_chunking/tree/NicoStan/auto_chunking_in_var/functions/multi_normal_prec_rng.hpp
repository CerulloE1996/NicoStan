#pragma once
//// multi_normal_prec_rng with one location vector (Stan's result one Eigen column of K draws), into the storage made
//// once (functions/draws_of_an_rng_in_storage_made_once.hpp, eigen_of_draws_in_storage_made_once): Stan's own body of
//// stan/math/prim/prob/multi_normal_prec_rng.hpp (the tree's own header, lines 42-87), its checks in its order and
//// its draws in its order from the same generator. The K x K Cholesky factor of S, the K draws z and the K results
//// each live in their own block of the storage made once. The factor is Eigen's own in-place routine, the one
//// S_ref.llt() runs (Eigen/src/Cholesky/LLT.h:407-408 and :456, llt_inplace<double, Lower>::blocked), on S copied into
//// its block, so no Eigen::LLT (which holds its own K x K copy) is made; the check is check_pos_definite(LLT)'s own
//// condition and message (stan/math/prim/err/check_pos_definite.hpp:83-89). llt_of_S.matrixU() is the factor's
//// transpose as an upper triangle (LLT.h, LLT_Traits<Lower>::getU); its solve(z) copies z then solves in place, so
//// the solve is done in place on z's block, then out = mu + z as stock. The result is given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_loc, class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, 1>> multi_normal_prec_rng_into_storage_made_once(
    const T_loc& mu, const Eigen::Matrix<double, -1, -1>& S, RNG& rng) {

      using boost::normal_distribution;
      using boost::variate_generator;
      static constexpr const char* function = "multi_normal_prec_rng";
      stan::math::check_positive(function, "Precision matrix rows", S.rows());
      stan::vector_seq_view<T_loc> mu_vec{mu};
      stan::math::check_positive(function, "number of location parameter vectors", mu_vec.size());
      const std::size_t size_mu = mu_vec[0].size();
      const std::size_t N = mu_vec.size();
      for (std::size_t i = 1; i < N; i++) {
            stan::math::check_size_match(function,
                                         "Size of one of the vectors of "
                                         "the location variable",
                                         mu_vec[i].size(),
                                         "Size of the first vector of the "
                                         "location variable",
                                         size_mu);
      }
      stan::math::check_size_match(function, "Rows of location parameter", size_mu, "Rows of S", S.rows());
      for (std::size_t i = 0; i < N; i++) {
            stan::math::check_finite(function, "Location parameter", mu_vec[i]);
      }
      const auto& S_ref = stan::math::to_ref(S);
      stan::math::check_finite(function, "Precision matrix", S_ref);
      stan::math::check_symmetric(function, "Precision matrix", S_ref);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> factor_of_S
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(S.rows(), S.cols());
      factor_of_S = S_ref;
      const bool factor_of_S_succeeded = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(factor_of_S) == -1;
      if (!factor_of_S_succeeded || !(factor_of_S.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error(function, "Matrix", " is not positive definite", "precision matrix argument");
      }
      variate_generator<RNG&, normal_distribution<> > std_normal_rng{rng, normal_distribution<>(0, 1)};
      Eigen::Map<Eigen::Matrix<double, -1, 1>> z
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(S.cols(), 1);
      for (int i = 0; i < S.cols(); i++) {
            z(i) = std_normal_rng();
      }
      factor_of_S.transpose().triangularView<Eigen::Upper>().solveInPlace(z);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> output
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(S.rows(), 1);
      output = stan::math::as_column_vector_or_scalar(mu_vec[0]) + z;
      return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(output.data(), output.rows());

}

}  // namespace chunked_functions
}  // namespace nico
