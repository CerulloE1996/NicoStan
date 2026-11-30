#pragma once
//// ones_array(K), chunk by chunk (agent 056 of the one worker, 25 Nov 2026): Stan's own body of
//// stan/math/prim/fun/ones_array.hpp (check_nonnegative of K, then K ones) with its K numbers in the engine's storage
//// made once (numbers_in_storage_made_once, range_of_an_array.hpp:96), not a new std::vector of K. Eigen's
//// setConstant(1) runs on each chunk's map at the calculator's chunk length; a view of the K numbers is returned by
//// reference (range_of_an_array, the view the engine gives for ones_int_array's integers_repeated). Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/ones_array_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <new>

namespace nico {
namespace chunked_functions {

inline const std::vector<double>& ones_array_by_chunks(const int K) {

      stan::math::check_nonnegative("ones_array", "size", K);
      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(K);
      double* const numbers = R > 0 ? ac::numbers_in_storage_made_once(R) : nullptr;
      const long rows_of_a_chunk
          = R > 0 ? rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<std::vector<double>>()) : 1;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            //// (Stan's own std::vector<double>(K, 1), on the chunk)
            Eigen::Map<Eigen::Matrix<double, -1, 1>>(numbers + s, m).setConstant(1);
      }
      void* const view = ac::bytes_of_the_arena_or_of_the_thread(sizeof(ac::range_of_an_array<double>));
      return *new (view) ac::range_of_an_array<double>(numbers, static_cast<std::size_t>(R));

}

}  // namespace chunked_functions
}  // namespace nico
