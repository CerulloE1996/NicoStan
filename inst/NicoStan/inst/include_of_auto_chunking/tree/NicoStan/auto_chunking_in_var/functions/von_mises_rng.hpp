#pragma once
//// The chunked route of Stan's von Mises draws with an array of draws (mu or kappa a container), its draws into the
//// storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/von_mises_rng.hpp (the tree's own header, its body inside nico_body_of_the_call), its checks
//// in its order and its draws in its order from the same generator (the same rejection loop), written into the
//// storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes, and given as a view.
//// Copied from functions/normal_rng.hpp. (Stan's local generator object is named unit_uniform_draw here, the only
//// change of a name.)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_conc, class RNG>
inline const std::vector<double>& von_mises_rng_into_storage_made_once(const T_loc& mu,
                                                                        const T_conc& kappa,
                                                                        RNG& rng) {

      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      using stan::math::TWO_PI;
      using stan::math::pi;
      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_kappa_ref = stan::ref_type_t<T_conc>;
      static constexpr const char* function = "von_mises_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale parameter", kappa);
      T_mu_ref mu_ref = mu;
      T_kappa_ref kappa_ref = kappa;
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_nonnegative(function, "Scale parameter", kappa_ref);
      stan::math::check_finite(function, "Scale parameter", kappa_ref);
      stan::scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
      stan::scalar_seq_view<T_kappa_ref> kappa_vec(kappa_ref);
      const std::size_t N = stan::math::max_size(mu, kappa_ref);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > unit_uniform_draw(rng,
                                                                              uniform_real_distribution<>(0.0, 1.0));
      for (std::size_t n = 0; n < N; ++n) {
            //// (stock's own threshold 1.4e-8, prim/prob/von_mises_rng.hpp body: near zero it is a circular uniform)
            if (kappa_vec[n] < 1.4e-8) {
                  output[n] = (unit_uniform_draw() - 0.5) * TWO_PI
                              + std::fmod(std::fmod(mu_vec[n], TWO_PI) + TWO_PI, TWO_PI);
                  continue;
            }
            double r = 1 + std::pow((1 + 4 * kappa_vec[n] * kappa_vec[n]), 0.5);
            double rho = 0.5 * (r - std::pow(2 * r, 0.5)) / kappa_vec[n];
            double s = 0.5 * (1 + rho * rho) / rho;
            bool done = false;
            double W;
            while (!done) {
                  double Z = std::cos(pi() * unit_uniform_draw());
                  W = (1 + s * Z) / (s + Z);
                  double Y = kappa_vec[n] * (s - W);
                  double U2 = unit_uniform_draw();
                  done = Y * (2 - Y) - U2 > 0;
                  if (!done) {
                        done = std::log(Y / U2) + 1 - Y >= 0;
                  }
            }
            double U3 = unit_uniform_draw() - 0.5;
            double sign = ((U3 >= 0) - (U3 <= 0));
            output[n] = sign * std::acos(W) + std::fmod(std::fmod(mu_vec[n], TWO_PI) + TWO_PI, TWO_PI);
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
