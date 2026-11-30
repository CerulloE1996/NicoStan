#pragma once
//// bernoulli_logit_glm_rng with an array of draws, copied from functions/normal_rng.hpp: Stan's own body of
//// stan/math/prim/prob/bernoulli_logit_glm_rng.hpp (its checks in its order, x_beta = x * beta (or the row sums of
//// x * beta for a scalar beta), then the M draws from the same generator). x_beta (M numbers) and the M draws are
//// written into the storage made once instead of the Eigen::Matrix<double, -1, 1> and the VectorBuilder Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
//// #include <stan/math/prim/functor/forward_as.hpp>   (no such file; agent 063, 25 Nov 21:15: it is in prim/meta)
#include <stan/math/prim/meta/forward_as.hpp>
#include <boost/random/bernoulli_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_alpha, typename T_beta, class RNG>
inline const std::vector<int>& bernoulli_logit_glm_rng_into_storage_made_once(const T_x& x, const T_alpha& alpha,
                                                                               const T_beta& beta, RNG& rng) {

      using boost::bernoulli_distribution;
      using boost::variate_generator;
      using T_x_ref = stan::ref_type_t<T_x>;
      using T_alpha_ref = stan::ref_type_t<T_alpha>;
      using T_beta_ref = stan::ref_type_t<T_beta>;
      const std::size_t N = x.cols();
      const std::size_t M = x.rows();
      static constexpr const char* function = "bernoulli_logit_glm_rng";
      stan::math::check_consistent_size(function, "Weight vector", beta, N);
      stan::math::check_consistent_size(function, "Vector of intercepts", alpha, M);
      T_x_ref x_ref = x;
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_finite(function, "Matrix of independent variables", x_ref);
      stan::math::check_finite(function, "Weight vector", beta_ref);
      stan::math::check_finite(function, "Intercept", alpha_ref);
      const auto& beta_vector = stan::math::as_column_vector_or_scalar(beta_ref);
      void* place_of_the_view_of_x_beta = nullptr;
      double* const x_beta_numbers = draws_in_storage_made_once<double>(M, place_of_the_view_of_x_beta);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> x_beta(x_beta_numbers, static_cast<Eigen::Index>(M));
      if constexpr (stan::is_vector<T_beta>::value) {
            x_beta.noalias() = x_ref * beta_vector;
      } else {
            x_beta = (x_ref.array() * stan::math::forward_as<double>(beta_vector)).rowwise().sum();
      }
      stan::scalar_seq_view<T_alpha> alpha_vec(alpha_ref);
      void* place_of_the_view = nullptr;
      int* const output = draws_in_storage_made_once<int>(M, place_of_the_view);
      for (std::size_t m = 0; m < M; ++m) {
            double theta_m = alpha_vec[m] + x_beta(m);
            variate_generator<RNG&, bernoulli_distribution<> > draw_of_stan(
                rng, bernoulli_distribution<>(stan::math::inv_logit(theta_m)));
            output[m] = draw_of_stan();
      }
      return view_of_the_draws(output, M, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
