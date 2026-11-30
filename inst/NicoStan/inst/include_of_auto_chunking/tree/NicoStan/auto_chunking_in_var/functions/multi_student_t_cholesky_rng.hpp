#pragma once
//// multi_student_t_cholesky_rng with one location vector (Stan's result one Eigen column of K draws), into the storage
//// made once (functions/draws_of_an_rng_in_storage_made_once.hpp, eigen_of_draws_in_storage_made_once): Stan's own body
//// of stan/math/prim/prob/multi_student_t_cholesky_rng.hpp (the tree's own header, lines 55-94), its checks in its
//// order and its draws in its order from the same generator (the normal generator made first, then w from
//// inv_gamma_rng, then the K normals, as stock). The K draws z and the K results each live in their own block of the
//// storage made once; L is read where it is. The result is given as a view. output = mu + L z of stock is written
//// out.noalias() = L z, then out += mu: the same Eigen product kernel stock's temporary used, and the same one
//// addition per element (a + b = b + a).
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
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

namespace nico {
namespace chunked_functions {

template <typename T_loc, class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, 1>> multi_student_t_cholesky_rng_into_storage_made_once(
    const double nu, const T_loc& mu, const Eigen::Matrix<double, -1, -1>& L, RNG& rng) {

      using boost::normal_distribution;
      using boost::variate_generator;
      static constexpr const char* function = "multi_student_t_cholesky_rng";
      stan::math::check_not_nan(function, "Degrees of freedom parameter", nu);
      stan::math::check_positive(function, "Degrees of freedom parameter", nu);
      stan::math::check_positive(function, "Scale matrix rows", L.rows());
      stan::vector_seq_view<T_loc> mu_vec{mu};
      const std::size_t N = stan::math::size_mvt(mu);
      for (std::size_t i = 1; i < N; i++) {
            stan::math::check_size_match(function,
                                         "Size of one of the vectors of "
                                         "the location variable",
                                         mu_vec[i].size(),
                                         "Size of the first vector of the "
                                         "location variable",
                                         mu_vec[i - 1].size());
      }
      stan::math::check_size_match(function, "Size of random variable", mu_vec[0].size(), "rows of scale parameter",
                                   L.rows());
      for (std::size_t i = 0; i < N; i++) {
            stan::math::check_finite(function, "Location parameter", mu_vec[i]);
      }
      const auto& L_ref = stan::math::to_ref(L);
      stan::math::check_cholesky_factor(function, "L matrix", L_ref);
      variate_generator<RNG&, normal_distribution<> > std_normal_rng{rng, normal_distribution<>(0, 1)};
      const double w = stan::math::inv_gamma_rng(nu / 2, nu / 2, rng);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> z
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(L.cols(), 1);
      for (int i = 0; i < L.cols(); i++) {
            z(i) = std_normal_rng();
      }
      z *= std::sqrt(w);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> output
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(L.rows(), 1);
      output.noalias() = L * z;
      output += stan::math::as_column_vector_or_scalar(mu_vec[0]);
      return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(output.data(), output.rows());

}

}  // namespace chunked_functions
}  // namespace nico
