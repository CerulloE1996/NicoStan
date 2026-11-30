#pragma once
//// categorical_rng, its K running sums (Stan's index) in the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp: eigen_of_draws_in_storage_made_once): Stan's own body of
//// stan/math/prim/prob/categorical_rng.hpp, its check, its one uniform draw from the same generator and its search, in
//// its order; index is Stan's cumulative_sum of theta (Stan's own body of prim/fun/cumulative_sum.hpp for an Eigen
//// vector: std::partial_sum in order) written into the block made once instead of the K-vector Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random/uniform_01.hpp>
#include <boost/random/variate_generator.hpp>
#include <functional>
#include <numeric>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline int categorical_rng_with_storage_made_once(const Eigen::Matrix<double, -1, 1>& theta,
                                                  RNG& rng) {

      using boost::uniform_01;
      using boost::variate_generator;
      static constexpr const char* function = "categorical_rng";
      stan::math::check_simplex(function, "Probabilities parameter", theta);
      variate_generator<RNG&, uniform_01<> > uniform01_rng{rng, uniform_01<>()};
      Eigen::Map<Eigen::Matrix<double, -1, 1>> index
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(theta.rows(), 1);
      if (theta.size() > 0) {
            std::partial_sum(theta.data(), theta.data() + theta.size(), index.data(), std::plus<double>());
      }
      double c = uniform01_rng();
      int b = 0;
      while (c > index(b, 0)) {
            b++;
      }
      return b + 1;

}

}  // namespace chunked_functions
}  // namespace nico
