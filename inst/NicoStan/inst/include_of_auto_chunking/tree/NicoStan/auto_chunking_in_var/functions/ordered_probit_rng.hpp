#pragma once
//// ordered_probit_rng, its K + 1 category probabilities in the storage made once: Stan's own body of
//// stan/math/prim/prob/ordered_probit_rng.hpp (the tree's own header, lines 21-33), its checks in its order, the
//// probabilities cut written into the storage made once instead of the vector cut(K + 1) Stan makes; then Stan's own
//// categorical_rng(cut, rng) (stan/math/prim/prob/categorical_rng.hpp: check_simplex, one uniform draw, the first
//// category whose cumulative sum passes it), its cumulative sum written in the same storage instead of the vector
//// index Stan makes. The one int Stan gives. Copied from functions/ordered_logistic_rng.hpp. Stan's
//// variate_generator<RNG&, uniform_01<>>(rng, uniform_01<>())() is uniform_01<>()(rng) (boost
//// variate_generator::operator()), so the one draw is the same.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Phi.hpp>
#include <boost/random/uniform_01.hpp>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline int ordered_probit_rng_in_storage_made_once(const double eta,
                                                   const Eigen::Matrix<double, -1, 1>& c,
                                                   RNG& rng) {

      using boost::uniform_01;
      using stan::math::Phi;
      static constexpr const char* function = "ordered_probit";
      stan::math::check_finite(function, "Location parameter", eta);
      stan::math::check_greater(function, "Size of cut points parameter", c.size(), 0);
      stan::math::check_ordered(function, "Cut points vector", c);
      stan::math::check_finite(function, "Cut-points", c);
      const long K = static_cast<long>(c.rows()) + 1;
      //// (the probabilities cut, then their cumulative sum index, both in one piece of the storage made once)
      double* const two_columns = ::nico::auto_chunking::numbers_in_storage_made_once(2 * K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> cut(two_columns, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> index(two_columns + K, K);
      cut(0) = 1 - Phi(eta - c(0));
      for (int j = 1; j < c.rows(); j++) {
            cut(j) = Phi(eta - c(j - 1)) - Phi(eta - c(j));
      }
      cut(c.rows()) = Phi(eta - c(c.rows() - 1));
      //// (Stan's own categorical_rng(cut, rng), its body here on the storage made once)
      stan::math::check_simplex("categorical_rng", "Probabilities parameter", cut);
      index.coeffRef(0) = cut.coeff(0);
      for (long i = 1; i < K; ++i) {
            index.coeffRef(i) = cut.coeff(i) + index.coeffRef(i - 1);
      }
      double u = uniform_01<>()(rng);
      int b = 0;
      while (u > index(b, 0)) {
            b++;
      }
      return b + 1;

}

}  // namespace chunked_functions
}  // namespace nico
