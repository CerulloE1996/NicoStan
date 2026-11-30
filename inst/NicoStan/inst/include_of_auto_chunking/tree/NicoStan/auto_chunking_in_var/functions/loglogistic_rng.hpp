#pragma once
//// loglogistic_rng with an array of draws (alpha or beta a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/loglogistic_rng.hpp
//// (the tree's own header, its body between the nico_body_of_the_call lines), its checks in its order and its draws in
//// its order from the same generator (Stan's variate_generator, made per draw as Stan does), written into the storage
//// made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <boost/random/uniform_01.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_scale, typename T_shape, class RNG>
inline const std::vector<double>& loglogistic_rng_into_storage_made_once(const T_scale& alpha,
                                                                          const T_shape& beta,
                                                                          RNG& rng) {

      using boost::uniform_01;
      using boost::variate_generator;
      using std::pow;
      using T_alpha_ref = stan::ref_type_t<T_scale>;
      using T_beta_ref = stan::ref_type_t<T_shape>;
      static constexpr const char* function = "loglogistic_rng";
      stan::math::check_consistent_sizes(function, "Scale parameter", alpha, "Shape Parameter", beta);
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_positive_finite(function, "Scale parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Shape parameter", beta_ref);
      stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
      stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
      const std::size_t N = stan::math::max_size(alpha, beta);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            const double tmp = variate_generator<RNG&, uniform_01<> >(rng, uniform_01<>())();
            output[n] = alpha_vec[n] * pow(tmp / (1 - tmp), 1 / beta_vec[n]);
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
