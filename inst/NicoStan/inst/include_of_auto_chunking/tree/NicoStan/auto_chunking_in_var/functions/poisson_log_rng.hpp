#pragma once
//// poisson_log_rng with an array of draws (alpha a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/poisson_log_rng.hpp
//// (stock 2.37.0 lines 30-52), its checks in its order and its draws in its order from the same generator, written
//// into the storage made once instead of the VectorBuilder (std::vector<int> of N) Stan makes, and given as a view.
//// (copied from functions/normal_rng.hpp)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <boost/random/poisson_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_rate, class RNG>
inline const std::vector<int>& poisson_log_rng_into_storage_made_once(const T_rate& alpha,
                                                                      RNG& rng) {

      using boost::variate_generator;
      using boost::random::poisson_distribution;
      static constexpr const char* function = "poisson_log_rng";
      static constexpr double POISSON_MAX_LOG_RATE = 30 * stan::math::LOG_TWO;
      const auto& alpha_ref = stan::math::to_ref(alpha);
      stan::math::check_finite(function, "Log rate parameter", alpha_ref);
      stan::math::check_less(function, "Log rate parameter", alpha_ref, POISSON_MAX_LOG_RATE);
      stan::scalar_seq_view<T_rate> alpha_vec(alpha_ref);
      const std::size_t N = stan::math::size(alpha);
      void* place_of_the_view = nullptr;
      int* const output = draws_in_storage_made_once<int>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = variate_generator<RNG&, poisson_distribution<> >(rng,
                                                                         poisson_distribution<>(std::exp(alpha_vec[n])))();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
