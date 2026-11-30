#pragma once
//// categorical_logit_rng, its theta = softmax(beta) and its K running sums (Stan's index) each in its own block of the
//// storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp: eigen_of_draws_in_storage_made_once):
//// Stan's own body of stan/math/prim/prob/categorical_logit_rng.hpp, its check, its one uniform draw from the same
//// generator and its search, in its order; theta is the tree's own softmax body for numbers (prim/fun/softmax.hpp,
//// the NICOSTAN_AUTO_CHUNKING branch: exp(v - max), then times 1 / sum) and index Stan's cumulative_sum (prim/fun/
//// cumulative_sum.hpp for an Eigen vector: std::partial_sum in order), written into the blocks made once instead of
//// the two K-vectors Stan makes.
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
inline int categorical_logit_rng_with_storage_made_once(const Eigen::Matrix<double, -1, 1>& beta,
                                                        RNG& rng) {

      using boost::uniform_01;
      using boost::variate_generator;
      static constexpr const char* function = "categorical_logit_rng";
      stan::math::check_finite(function, "Log odds parameter", beta);
      variate_generator<RNG&, uniform_01<> > uniform01_rng{rng, uniform_01<>()};
      Eigen::Map<Eigen::Matrix<double, -1, 1>> theta
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(beta.size(), 1);
      if (beta.size() > 0) {
            const double max_v = beta.maxCoeff();
            theta.array() = (beta.array() - max_v).exp();
            const double inv_sum = 1.0 / theta.sum();
            theta.array() *= inv_sum;
      }
      Eigen::Map<Eigen::Matrix<double, -1, 1>> index
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(beta.size(), 1);
      if (beta.size() > 0) {
            std::partial_sum(theta.data(), theta.data() + theta.size(), index.data(), std::plus<double>());
      }
      double c = uniform01_rng();
      int b = 0;
      while (c > index(b)) {
            b++;
      }
      return b + 1;

}

}  // namespace chunked_functions
}  // namespace nico
