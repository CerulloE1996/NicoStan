#pragma once
//// one_hot_int_array(K, k) (agent 056 of the one worker, 25 Nov 2026): Stan's own body of
//// stan/math/prim/fun/one_hot_int_array.hpp (check_positive of K, check_bounded of k in 1..K, K zeros with a 1 at place
//// k) with its K integers filled into the engine's storage made once and a view of them returned by reference: the
//// engine's own view_of_integers_filled_in (range_of_an_array.hpp:85), the same one ones_int_array's integers_repeated
//// uses (operations_piece_12.hpp:3133). No std::vector of K is made.
#include <NicoStan/auto_chunking_in_var/functions/one_hot_int_array_declared.hpp>
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
#include <stan/math/prim/err.hpp>
#include <cstddef>

namespace nico {
namespace chunked_functions {

inline const std::vector<int>& one_hot_int_array_by_chunks(const int K,
                                                          const int k) {

      static constexpr const char* function = "one_hot_int_array";
      stan::math::check_positive(function, "size", K);
      stan::math::check_bounded(function, "k", k, 1, K);
      const std::size_t place_of_the_one = static_cast<std::size_t>(k - 1);
      return ::nico::auto_chunking::view_of_integers_filled_in(
          static_cast<std::size_t>(K),
          [place_of_the_one](const std::size_t i) { return i == place_of_the_one ? 1 : 0; });

}

}  // namespace chunked_functions
}  // namespace nico
