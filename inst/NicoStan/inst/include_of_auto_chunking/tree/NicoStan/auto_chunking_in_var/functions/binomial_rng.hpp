#pragma once
//// binomial_rng with an array of draws (N or theta a container), copied from functions/normal_rng.hpp: Stan's own body
//// of stan/math/prim/prob/binomial_rng.hpp (its checks and its draws in its order from the same generator), written
//// into the storage made once instead of the VectorBuilder (std::vector<int> of M) Stan makes, and given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <boost/random/binomial_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_N, typename T_theta, class RNG>
inline const std::vector<int>& binomial_rng_into_storage_made_once(const T_N& N, const T_theta& theta, RNG& rng) {

      using boost::binomial_distribution;
      using boost::variate_generator;
      using T_N_ref = stan::ref_type_t<T_N>;
      using T_theta_ref = stan::ref_type_t<T_theta>;
      static constexpr const char* function = "binomial_rng";
      stan::math::check_consistent_sizes(function, "Population size parameter", N, "Probability Parameter", theta);
      T_N_ref N_ref = N;
      T_theta_ref theta_ref = theta;
      stan::math::check_nonnegative(function, "Population size parameter", N_ref);
      stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta_ref), 0.0, 1.0);
      stan::scalar_seq_view<T_N_ref> N_vec(N_ref);
      stan::scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
      const std::size_t M = stan::math::max_size(N, theta);
      void* place_of_the_view = nullptr;
      int* const output = draws_in_storage_made_once<int>(M, place_of_the_view);
      for (std::size_t m = 0; m < M; ++m) {
            variate_generator<RNG&, binomial_distribution<> > draw_of_stan(
                rng, binomial_distribution<>(N_vec[m], theta_vec[m]));
            output[m] = draw_of_stan();
      }
      return view_of_the_draws(output, M, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
