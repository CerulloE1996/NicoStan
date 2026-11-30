#pragma once
//// scaled_inv_chi_square_rng with an array of draws (nu or s a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/scaled_inv_chi_square_rng.hpp (stock 2.37.0 lines 34-59), its checks in its order and its
//// draws in its order from the same generator, written into the storage made once instead of the VectorBuilder
//// (std::vector<double> of N) Stan makes, and given as a view. (copied from functions/normal_rng.hpp)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/chi_squared_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_deg, typename T_scale, class RNG>
inline const std::vector<double>& scaled_inv_chi_square_rng_into_storage_made_once(const T_deg& nu,
                                                                                   const T_scale& s,
                                                                                   RNG& rng) {

      using boost::variate_generator;
      using boost::random::chi_squared_distribution;
      static constexpr const char* function = "scaled_inv_chi_square_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", nu, "Scale Parameter", s);
      const auto& nu_ref = stan::math::to_ref(nu);
      const auto& s_ref = stan::math::to_ref(s);
      stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", s_ref);
      stan::scalar_seq_view<T_deg> nu_vec(nu_ref);
      stan::scalar_seq_view<T_scale> s_vec(s_ref);
      const std::size_t N = stan::math::max_size(nu, s);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = nu_vec[n] * s_vec[n] * s_vec[n]
                        / variate_generator<RNG&, chi_squared_distribution<> >(rng,
                                                                               chi_squared_distribution<>(nu_vec[n]))();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
