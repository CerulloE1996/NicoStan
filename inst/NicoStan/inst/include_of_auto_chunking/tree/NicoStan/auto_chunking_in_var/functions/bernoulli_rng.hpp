#pragma once
//// bernoulli_rng with an array of draws (theta a container), copied from functions/normal_rng.hpp: Stan's own body
//// of stan/math/prim/prob/bernoulli_rng.hpp (its checks and its draws in its order from the same generator), written
//// into the storage made once instead of the VectorBuilder (std::vector<int> of N) Stan makes, and given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <boost/random/bernoulli_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_theta, class RNG>
inline const std::vector<int>& bernoulli_rng_into_storage_made_once(const T_theta& theta, RNG& rng) {

      using boost::bernoulli_distribution;
      using boost::variate_generator;
      static constexpr const char* function = "bernoulli_rng";
      stan::ref_type_t<T_theta> theta_ref = theta;
      stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta_ref), 0.0, 1.0);
      stan::scalar_seq_view<T_theta> theta_vec(theta_ref);
      const std::size_t N = stan::math::size(theta);
      void* place_of_the_view = nullptr;
      int* const output = draws_in_storage_made_once<int>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            variate_generator<RNG&, bernoulli_distribution<> > draw_of_stan(rng, bernoulli_distribution<>(theta_vec[n]));
            output[n] = draw_of_stan();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
