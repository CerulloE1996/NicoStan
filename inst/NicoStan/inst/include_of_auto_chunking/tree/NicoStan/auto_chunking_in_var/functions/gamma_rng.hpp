#pragma once
//// gamma_rng with an array of draws (alpha or beta a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/gamma_rng.hpp
//// (the tree's own header, its body below the gate), its checks in its order and its draws in its order from the same
//// generator, written into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_shape, typename T_inv, class RNG>
inline const std::vector<double>& gamma_rng_into_storage_made_once(const T_shape& alpha,
                                                                    const T_inv& beta,
                                                                    RNG& rng) {

      using boost::gamma_distribution;
      using boost::variate_generator;
      using T_alpha_ref = stan::ref_type_t<T_shape>;
      using T_beta_ref = stan::ref_type_t<T_inv>;
      static constexpr const char* function = "gamma_rng";
      stan::math::check_consistent_sizes(function, "Shape parameter", alpha, "Inverse scale Parameter", beta);
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Inverse scale parameter", beta_ref);
      stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
      stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
      const std::size_t N = stan::math::max_size(alpha, beta);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            //// (Stan's own: convert rate (inverse scale) argument to scale for boost)
            variate_generator<RNG&, gamma_distribution<> > gamma_rng{
                rng, gamma_distribution<>(alpha_vec[n], 1 / static_cast<double>(beta_vec[n]))};
            output[n] = gamma_rng();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
