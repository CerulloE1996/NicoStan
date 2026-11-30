#pragma once
//// inv_gamma_rng with an array of draws (alpha or beta a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/inv_gamma_rng.hpp
//// (the tree's own header, its body between the nico_body_of_the_call lines), its checks in its order and its draws in
//// its order from the same generator (Stan's variate_generator, made per draw as Stan does), written into the storage
//// made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_shape, typename T_scale, class RNG>
inline const std::vector<double>& inv_gamma_rng_into_storage_made_once(const T_shape& alpha,
                                                                        const T_scale& beta,
                                                                        RNG& rng) {

      using boost::variate_generator;
      using boost::random::gamma_distribution;
      using T_alpha_ref = stan::ref_type_t<T_shape>;
      using T_beta_ref = stan::ref_type_t<T_scale>;
      static constexpr const char* function = "inv_gamma_rng";
      stan::math::check_consistent_sizes(function, "Shape parameter", alpha, "Scale Parameter", beta);
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Scale parameter", beta_ref);
      stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
      stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
      const std::size_t N = stan::math::max_size(alpha, beta);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = 1 / variate_generator<RNG&, gamma_distribution<> >(
                                rng, gamma_distribution<>(alpha_vec[n], 1 / static_cast<double>(beta_vec[n])))();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
