#pragma once
//// student_t_rng with an array of draws (nu, mu or sigma a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/student_t_rng.hpp
//// (the tree's own header, its body inside nico_body_of_the_call), its checks in its order and its draws in its order
//// from the same generator, written into the storage made once instead of the VectorBuilder (std::vector<double> of N)
//// Stan makes, and given as a view. Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/student_t_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_deg, typename T_loc, typename T_scale, class RNG>
inline const std::vector<double>& student_t_rng_into_storage_made_once(const T_deg& nu,
                                                                        const T_loc& mu,
                                                                        const T_scale& sigma,
                                                                        RNG& rng) {

      using T_nu_ref = stan::ref_type_t<T_deg>;
      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_sigma_ref = stan::ref_type_t<T_scale>;
      using boost::variate_generator;
      using boost::random::student_t_distribution;
      static constexpr const char* function = "student_t_rng";
      stan::math::check_consistent_sizes(function, "Degrees of freedom parameter", nu, "Location parameter", mu,
                                         "Scale Parameter", sigma);
      T_nu_ref nu_ref = nu;
      T_mu_ref mu_ref = mu;
      T_sigma_ref sigma_ref = sigma;
      stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
      stan::scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
      stan::scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
      const std::size_t N = stan::math::max_size(nu, mu, sigma);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            variate_generator<RNG&, student_t_distribution<> > rng_unit_student_t(rng,
                                                                                  student_t_distribution<>(nu_vec[n]));
            output[n] = mu_vec[n] + sigma_vec[n] * rng_unit_student_t();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
