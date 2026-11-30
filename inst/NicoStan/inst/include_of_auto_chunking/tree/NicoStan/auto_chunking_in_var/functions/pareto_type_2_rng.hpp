#pragma once
//// pareto_type_2_rng with an array of draws (mu, lambda or alpha a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/pareto_type_2_rng.hpp
//// (stock 2.37.0 lines 40-71), its checks in its order and its draws in its order from the same generator, written
//// into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// (copied from functions/normal_rng.hpp; Stan's one generator made before the loop, kept as Stan makes it)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_scale, typename T_shape, class RNG>
inline const std::vector<double>& pareto_type_2_rng_into_storage_made_once(const T_loc& mu,
                                                                            const T_scale& lambda,
                                                                            const T_shape& alpha,
                                                                            RNG& rng) {

      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      static constexpr const char* function = "pareto_type_2_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter", lambda,
                                         "Shape Parameter", alpha);
      const auto& mu_ref = stan::math::to_ref(mu);
      const auto& lambda_ref = stan::math::to_ref(lambda);
      const auto& alpha_ref = stan::math::to_ref(alpha);
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", lambda_ref);
      stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
      stan::scalar_seq_view<T_loc> mu_vec(mu_ref);
      stan::scalar_seq_view<T_scale> lambda_vec(lambda_ref);
      stan::scalar_seq_view<T_shape> alpha_vec(alpha_ref);
      const std::size_t N = stan::math::max_size(mu, lambda, alpha);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > uniform_rng{rng, uniform_real_distribution<>(0.0, 1.0)};
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = (std::pow(1.0 - uniform_rng(), -1.0 / alpha_vec[n]) - 1.0) * lambda_vec[n] + mu_vec[n];
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
