#pragma once
//// double_exponential_rng with an array of draws (mu or sigma a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/double_exponential_rng.hpp, its checks in its order, its one generator made before the loop as
//// Stan makes it and its draws in its order, written into the storage made once instead of the VectorBuilder
//// (std::vector<double> of N) Stan makes, and given as a view (as functions/normal_rng.hpp).
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_scale, class RNG>
inline const std::vector<double>& double_exponential_rng_into_storage_made_once(const T_loc& mu,
                                                                                 const T_scale& sigma,
                                                                                 RNG& rng) {

      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_sigma_ref = stan::ref_type_t<T_scale>;
      static constexpr const char* function = "double_exponential_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter", sigma);
      T_mu_ref mu_ref = mu;
      T_sigma_ref sigma_ref = sigma;
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::scalar_seq_view<T_mu_ref> mu_vec{mu_ref};
      stan::scalar_seq_view<T_sigma_ref> sigma_vec{sigma_ref};
      const std::size_t N = stan::math::max_size(mu, sigma);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > draw_of_z{rng, uniform_real_distribution<>(-1.0, 1.0)};
      for (std::size_t n = 0; n < N; ++n) {
            double z = draw_of_z();
            output[n] = mu_vec[n] - ((z > 0) ? 1.0 : -1.0) * sigma_vec[n] * std::log(std::abs(z));
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
