#pragma once
//// rayleigh_rng with an array of draws (sigma a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/rayleigh_rng.hpp
//// (stock 2.37.0 lines 29-49), its checks in its order and its draws in its order from the same generator, written
//// into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// (copied from functions/normal_rng.hpp; Stan's one generator made before the loop, kept as Stan makes it)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_scale, class RNG>
inline const std::vector<double>& rayleigh_rng_into_storage_made_once(const T_scale& sigma,
                                                                      RNG& rng) {

      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      static constexpr const char* function = "rayleigh_rng";
      const auto& sigma_ref = stan::math::to_ref(sigma);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::scalar_seq_view<T_scale> sigma_vec(sigma_ref);
      const std::size_t N = stan::math::size(sigma);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > uniform_rng{rng, uniform_real_distribution<>(0.0, 1.0)};
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = sigma_vec[n] * std::sqrt(-2.0 * std::log(uniform_rng()));
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
