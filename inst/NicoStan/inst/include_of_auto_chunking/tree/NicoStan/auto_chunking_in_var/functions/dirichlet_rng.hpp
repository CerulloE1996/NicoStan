#pragma once
//// dirichlet_rng, its K draws (log_y and theta, or y) each in its own block of the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp: eigen_of_draws_in_storage_made_once), given as a view of the
//// result (result_of_an_rng<Eigen::Matrix<double, -1, 1>>): Stan's own body of stan/math/prim/prob/dirichlet_rng.hpp,
//// both of its algorithms, its draws in its order from the same generator. The last line of the standard algorithm,
//// Stan's y / y.sum(), is y.sum() taken once and every y divided by it, in place in its block.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, 1>> dirichlet_rng_into_storage_made_once(
    const Eigen::Matrix<double, -1, 1>& alpha,
    RNG& rng) {

      using boost::gamma_distribution;
      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      using std::exp;
      using std::log;

      // separate algorithm if any parameter is less than 1
      if (alpha.minCoeff() < 1) {
            variate_generator<RNG&, uniform_real_distribution<> > uniform_rng{
                rng, uniform_real_distribution<>(0.0, 1.0)};
            Eigen::Map<Eigen::Matrix<double, -1, 1>> log_y
                = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(alpha.size(), 1);
            for (int i = 0; i < alpha.size(); ++i) {
                  variate_generator<RNG&, gamma_distribution<> > gamma_rng{rng, gamma_distribution<>(alpha(i) + 1, 1)};
                  double log_u = log(uniform_rng());
                  log_y(i) = log(gamma_rng()) + log_u / alpha(i);
            }
            double log_sum_y = stan::math::log_sum_exp(log_y);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> theta
                = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(alpha.size(), 1);
            for (int i = 0; i < alpha.size(); ++i) {
                  theta(i) = exp(log_y(i) - log_sum_y);
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(theta.data(), theta.size());
      }

      // standard normalized gamma algorithm
      Eigen::Map<Eigen::Matrix<double, -1, 1>> y
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(alpha.rows(), 1);
      for (int i = 0; i < alpha.rows(); i++) {
            variate_generator<RNG&, gamma_distribution<> > gamma_rng{rng, gamma_distribution<>(alpha(i, 0), 1e-7)};
            y(i) = gamma_rng();
      }
      const double sum_of_y = y.sum();
      y.array() /= sum_of_y;
      return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(y.data(), y.size());

}

}  // namespace chunked_functions
}  // namespace nico
