#pragma once
//// skew_normal_rng with an array of draws (mu, sigma or alpha a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/skew_normal_rng.hpp
//// (stock 2.37.0 lines 38-74), its checks in its order and its draws in its order from the same generator, written
//// into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// (copied from functions/normal_rng.hpp; Stan's one generator made before the loop, kept as Stan makes it)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_scale, typename T_shape, class RNG>
inline const std::vector<double>& skew_normal_rng_into_storage_made_once(const T_loc& mu,
                                                                         const T_scale& sigma,
                                                                         const T_shape& alpha,
                                                                         RNG& rng) {

      using boost::variate_generator;
      using boost::random::normal_distribution;
      static constexpr const char* function = "skew_normal_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter", sigma,
                                         "Shape Parameter", alpha);
      const auto& mu_ref = stan::math::to_ref(mu);
      const auto& sigma_ref = stan::math::to_ref(sigma);
      const auto& alpha_ref = stan::math::to_ref(alpha);
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::math::check_finite(function, "Shape parameter", alpha_ref);
      stan::scalar_seq_view<T_loc> mu_vec(mu_ref);
      stan::scalar_seq_view<T_scale> sigma_vec(sigma_ref);
      stan::scalar_seq_view<T_shape> alpha_vec(alpha_ref);
      const std::size_t N = stan::math::max_size(mu, sigma, alpha);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, normal_distribution<> > norm_rng{rng, normal_distribution<>(0, 1)};
      for (std::size_t n = 0; n < N; ++n) {
            double r1 = norm_rng();
            double r2 = norm_rng();
            if (r2 > alpha_vec[n] * r1) {
                  r1 = -r1;
            }
            output[n] = mu_vec[n] + sigma_vec[n] * r1;
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
