#pragma once
//// The chunked route of Stan's uniform draws with an array of draws (alpha or beta a container), its draws into the
//// storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/uniform_rng.hpp (the tree's own header, its body inside nico_body_of_the_call), its checks in
//// its order and its draws in its order from the same generator, written into the storage made once instead of the
//// VectorBuilder (std::vector<double> of N) Stan makes, and given as a view. Copied from functions/normal_rng.hpp.
//// (Stan's local generator object is named unit_uniform_draw here, the only change of a name.)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_alpha, typename T_beta, class RNG>
inline const std::vector<double>& uniform_rng_into_storage_made_once(const T_alpha& alpha,
                                                                      const T_beta& beta,
                                                                      RNG& rng) {

      using T_alpha_ref = stan::ref_type_t<T_alpha>;
      using T_beta_ref = stan::ref_type_t<T_beta>;
      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      static constexpr const char* function = "uniform_rng";
      stan::math::check_consistent_sizes(function, "Lower bound parameter", alpha, "Upper bound parameter", beta);
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_finite(function, "Lower bound parameter", alpha_ref);
      stan::math::check_finite(function, "Upper bound parameter", beta_ref);
      stan::math::check_greater(function, "Upper bound parameter", beta_ref, alpha_ref);
      stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
      stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
      const std::size_t N = stan::math::max_size(alpha, beta);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > unit_uniform_draw(rng,
                                                                              uniform_real_distribution<>(0.0, 1.0));
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = (beta_vec[n] - alpha_vec[n]) * unit_uniform_draw() + alpha_vec[n];
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
