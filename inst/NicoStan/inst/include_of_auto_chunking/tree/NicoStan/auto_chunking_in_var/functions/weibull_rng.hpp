#pragma once
//// The chunked route of Stan's Weibull draws with an array of draws (alpha or sigma a container), its draws into the
//// storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/weibull_rng.hpp (the tree's own header, its body inside nico_body_of_the_call), its checks in
//// its order and its draws in its order from the same generator, written into the storage made once instead of the
//// VectorBuilder (std::vector<double> of N) Stan makes, and given as a view. Copied from functions/normal_rng.hpp.
//// (Stan's local generator object is named weibull_draw here, the only change of a name.)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/weibull_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_shape, typename T_scale, class RNG>
inline const std::vector<double>& weibull_rng_into_storage_made_once(const T_shape& alpha,
                                                                      const T_scale& sigma,
                                                                      RNG& rng) {

      using boost::variate_generator;
      using boost::random::weibull_distribution;
      using T_alpha_ref = stan::ref_type_t<T_shape>;
      using T_sigma_ref = stan::ref_type_t<T_scale>;
      static constexpr const char* function = "weibull_rng";
      stan::math::check_consistent_sizes(function, "Shape parameter", alpha, "Scale Parameter", sigma);
      T_alpha_ref alpha_ref = alpha;
      T_sigma_ref sigma_ref = sigma;
      stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
      stan::scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
      const std::size_t N = stan::math::max_size(alpha, sigma);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            variate_generator<RNG&, weibull_distribution<> > weibull_draw(rng,
                                                                          weibull_distribution<>(alpha_vec[n],
                                                                                                 sigma_vec[n]));
            output[n] = weibull_draw();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
