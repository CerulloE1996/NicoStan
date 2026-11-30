#pragma once
//// pareto_rng with an array of draws (y_min or alpha a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/pareto_rng.hpp (the
//// tree's own header, lines 44-64), its checks in its order and its draws in its order from the same generator,
//// written into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as
//// a view. Copied from functions/normal_rng.hpp. Stan's variate_generator<RNG&, D>(rng, d)() is d(rng) (boost
//// variate_generator::operator()), so the distribution is called on the generator as Boost does it.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/exponential_distribution.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_scale, typename T_shape, class RNG>
inline const std::vector<double>& pareto_rng_into_storage_made_once(const T_scale& y_min,
                                                                     const T_shape& alpha,
                                                                     RNG& rng) {

      using boost::exponential_distribution;
      static constexpr const char* function = "pareto_rng";
      stan::math::check_consistent_sizes(function, "Scale Parameter", y_min, "Shape parameter", alpha);
      const auto& y_min_ref = stan::math::to_ref(y_min);
      const auto& alpha_ref = stan::math::to_ref(alpha);
      stan::math::check_positive_finite(function, "Scale parameter", y_min_ref);
      stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
      stan::scalar_seq_view<T_scale> y_min_vec(y_min_ref);
      stan::scalar_seq_view<T_shape> alpha_vec(alpha_ref);
      const std::size_t N = stan::math::max_size(y_min, alpha);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = y_min_vec[n] * std::exp(exponential_distribution<>(alpha_vec[n])(rng));
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
