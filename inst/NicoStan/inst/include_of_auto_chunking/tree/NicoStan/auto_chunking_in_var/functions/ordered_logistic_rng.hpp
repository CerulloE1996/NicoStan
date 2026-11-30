#pragma once
//// ordered_logistic_rng, its K + 1 category probabilities in the storage made once: Stan's own body of
//// stan/math/prim/prob/ordered_logistic_rng.hpp (stock 2.37.0 lines 13-32), its checks in its order, the probabilities
//// cut written into the storage made once instead of the vector cut(K + 1) Stan makes; then Stan's own
//// categorical_rng(cut, rng) (stan/math/prim/prob/categorical_rng.hpp lines 13-33: check_simplex, one uniform draw,
//// the first category whose cumulative sum passes it), its cumulative sum (cumulative_sum.hpp lines 47-51) written in
//// the same storage instead of the vector index Stan makes. The one int Stan gives.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <boost/random/uniform_01.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline int ordered_logistic_rng_in_storage_made_once(const double eta,
                                                     const Eigen::Matrix<double, -1, 1>& c,
                                                     RNG& rng) {

      using boost::uniform_01;
      using boost::variate_generator;
      using stan::math::inv_logit;
      static constexpr const char* function = "ordered_logistic";
      stan::math::check_finite(function, "Location parameter", eta);
      stan::math::check_greater(function, "Size of cut points parameter", c.size(), 0);
      stan::math::check_ordered(function, "Cut points parameter", c);
      stan::math::check_finite(function, "Cut points parameter", c(c.size() - 1));
      stan::math::check_finite(function, "Cut points parameter", c(0));
      const long K = static_cast<long>(c.rows()) + 1;
      //// (the probabilities cut, then their cumulative sum index, both in one piece of the storage made once)
      double* const two_columns = ::nico::auto_chunking::numbers_in_storage_made_once(2 * K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> cut(two_columns, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> index(two_columns + K, K);
      cut(0) = 1 - inv_logit(eta - c(0));
      for (int j = 1; j < c.rows(); j++) {
            cut(j) = inv_logit(eta - c(j - 1)) - inv_logit(eta - c(j));
      }
      cut(c.rows()) = inv_logit(eta - c(c.rows() - 1));
      //// (Stan's own categorical_rng(cut, rng), its body here on the storage made once)
      stan::math::check_simplex("categorical_rng", "Probabilities parameter", cut);
      variate_generator<RNG&, uniform_01<> > uniform01_rng(rng, uniform_01<>());
      index.coeffRef(0) = cut.coeff(0);
      for (long i = 1; i < K; ++i) {
            index.coeffRef(i) = cut.coeff(i) + index.coeffRef(i - 1);
      }
      double u = uniform01_rng();
      int b = 0;
      while (u > index(b, 0)) {
            b++;
      }
      return b + 1;

}

}  // namespace chunked_functions
}  // namespace nico
