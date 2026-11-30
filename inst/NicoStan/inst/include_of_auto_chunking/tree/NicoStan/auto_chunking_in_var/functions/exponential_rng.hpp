#pragma once
//// exponential_rng with an array of draws (beta a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/exponential_rng.hpp
//// (the tree's own header, its body below the gate), its check in its order and its draws in its order from the same
//// generator, written into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <boost/random/exponential_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_inv, class RNG>
inline const std::vector<double>& exponential_rng_into_storage_made_once(const T_inv& beta,
                                                                          RNG& rng) {

      using boost::exponential_distribution;
      using boost::variate_generator;
      static constexpr const char* function = "exponential_rng";
      using T_beta_ref = stan::ref_type_t<T_inv>;
      T_beta_ref beta_ref = beta;
      stan::math::check_positive_finite(function, "Inverse scale parameter", beta_ref);
      stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
      const std::size_t N = stan::math::size(beta);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            variate_generator<RNG&, exponential_distribution<> > exp_rng{rng, exponential_distribution<>(beta_vec[n])};
            output[n] = exp_rng();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
