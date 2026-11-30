#pragma once
//// discrete_range_rng with an array of draws (lower or upper a container), its integer draws into the storage made
//// once (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/discrete_range_rng.hpp, its checks in its order and its draws in its order from the same
//// generator, written into the storage made once instead of the VectorBuilder (std::vector<int> of N) Stan makes,
//// and given as a view (as functions/normal_rng.hpp).
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_lower, typename T_upper, class RNG>
inline const std::vector<int>& discrete_range_rng_into_storage_made_once(const T_lower& lower,
                                                                          const T_upper& upper,
                                                                          RNG& rng) {

      static constexpr const char* function = "discrete_range_rng";
      using boost::variate_generator;
      using boost::random::uniform_int_distribution;
      stan::math::check_consistent_sizes(function, "Lower bound parameter", lower, "Upper bound parameter", upper);
      stan::math::check_greater_or_equal(function, "Upper bound parameter", upper, lower);
      stan::scalar_seq_view<T_lower> lower_vec{lower};
      stan::scalar_seq_view<T_upper> upper_vec{upper};
      const std::size_t N = stan::math::max_size(lower, upper);
      void* place_of_the_view = nullptr;
      int* const output = draws_in_storage_made_once<int>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            variate_generator<RNG&, uniform_int_distribution<>> draw_of_the_element{
                rng, uniform_int_distribution<>(lower_vec[n], upper_vec[n])};
            output[n] = draw_of_the_element();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
