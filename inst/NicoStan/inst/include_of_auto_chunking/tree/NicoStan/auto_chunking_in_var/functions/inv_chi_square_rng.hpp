#pragma once
//// inv_chi_square_rng with an array of draws (nu a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/inv_chi_square_rng.hpp
//// (the tree's own header, its body between the nico_body_of_the_call lines), its checks in its order and its draws in
//// its order from the same generator (Stan's variate_generator, made per draw as Stan does), written into the storage
//// made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <boost/random/chi_squared_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_deg, class RNG>
inline const std::vector<double>& inv_chi_square_rng_into_storage_made_once(const T_deg& nu,
                                                                             RNG& rng) {

      using boost::variate_generator;
      using boost::random::chi_squared_distribution;
      using T_nu_ref = stan::ref_type_t<T_deg>;
      static constexpr const char* function = "inv_chi_square_rng";
      T_nu_ref nu_ref = nu;
      stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
      stan::scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
      const std::size_t N = stan::math::size(nu);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = 1 / variate_generator<RNG&, chi_squared_distribution<> >(
                                rng, chi_squared_distribution<>(nu_vec[n]))();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
