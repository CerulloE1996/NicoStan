#pragma once
//// one_hot_row_vector(K, k), chunk by chunk (agent 056 of the one worker, 25 Nov 2026): Stan's own body of
//// stan/math/prim/fun/one_hot_row_vector.hpp (check_positive of K, check_bounded of k in 1..K, Eigen's Zero(K), then a 1
//// at place k) with its K numbers in the engine's storage made once (numbers_in_storage_made_once,
//// range_of_an_array.hpp:96: the numbers of the evaluation while one runs, else Stan's arena), not a new row vector of
//// K. Eigen's setZero runs on each chunk's map at the calculator's chunk length; a view of the K numbers is returned.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/one_hot_row_vector_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
#include <stan/math/prim/err.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

inline Eigen::Map<const Eigen::Matrix<double, 1, -1>> one_hot_row_vector_by_chunks(const int K,
                                                                                   const int k) {

      static constexpr const char* function = "one_hot_row_vector";
      stan::math::check_positive(function, "size", K);
      stan::math::check_bounded(function, "k", k, 1, K);
      const long R = static_cast<long>(K);
      double* const numbers = ::nico::auto_chunking::numbers_in_storage_made_once(R);
      const long rows_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<Eigen::Matrix<double, 1, -1>>());
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            //// (Stan's own Eigen::Matrix<double, 1, -1>::Zero(K), on the chunk)
            Eigen::Map<Eigen::Matrix<double, 1, -1>>(numbers + s, m).setZero();
      }
      //// (Stan's own ret(k - 1) = 1)
      numbers[k - 1] = 1;
      return Eigen::Map<const Eigen::Matrix<double, 1, -1>>(numbers, R);

}

}  // namespace chunked_functions
}  // namespace nico
