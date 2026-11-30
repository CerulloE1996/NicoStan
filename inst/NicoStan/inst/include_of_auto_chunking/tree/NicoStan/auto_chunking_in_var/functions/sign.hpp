#pragma once
//// sign of a column of vars, chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562;
//// agent 088, 25 Nov): Stan's own scalar sign of stan/math/prim/fun/sign.hpp ((z == 0) ? 0 : z < 0 ? -1 : 1, an int;
//// nothing on the tape, as stock's sign of a var puts nothing there) on each element, chunk by chunk. Stock gives an
//// Eigen expression of n ints that the model's assign makes into a container of n ints; here the n ints are written
//// into the storage made once (integers_in_storage_made_once, range_of_an_array.hpp:77, the numbers of the evaluation)
//// and given as a view (a Map), as draws_of_an_rng_in_storage_made_once.hpp gives an rng's int array. A column of no
//// more than min(50, chunk_size) rows, or a call with no evaluation running, takes its n ints from the same
//// integers_in_storage_made_once (Stan's arena only when no evaluation runs, as that helper gives them). (The other copies of sign on the machine are stock's scalar
//// and container sign, R_library_..._24_Nov/.../prim/fun/sign.hpp, torch's and JAGS's: none runs by chunks.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sign_declared.hpp>
#include <stan/math/prim/fun/sign.hpp>
#include <stan/math/rev/core.hpp>
#include <algorithm>
#include <cstddef>

namespace nico {
namespace chunked_functions {

template <typename T>
Eigen::Map<const Eigen::Matrix<int, -1, 1>> sign_by_chunks(const T& x) {

      using map_t = Eigen::Map<const Eigen::Matrix<int, -1, 1>>;
      const long R = static_cast<long>(x.size());
      if (runs_by_chunks(R) && rows_are_read_by_chunks(x)) {
            const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>());
            //// (x's store: its nodes, or a read of the nuisance block or of the parameters where it is)
            operand_run_by_chunks x_o = operand_of(x, R, 1);
            void* place_of_the_view = nullptr;
            int* const signs = ::nico::auto_chunking::integers_in_storage_made_once(static_cast<std::size_t>(R),
                                                                                    place_of_the_view);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long c = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(x_o, x, s, c);
                  //// (Stan's own scalar sign of each element's value, in stock's order)
                  for (long i = s; i < s + c; i++) signs[i] = stan::math::sign(x_o.value(i));
            }
            return map_t(signs, R);
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
      ////  evaluation runs outside a chunk)
      stop_if_stans_whole_body_would_run("sign", R);
      //// (a column of no more than min(50, chunk_size) rows, or no evaluation running: Stan's own sign of each element,
      ////  its ints also in the storage made once (integers_in_storage_made_once: the numbers of the evaluation while one
      ////  runs, else Stan's arena, operations_piece_00.hpp:4566); #3's QC 21:5x, the arena array of R ints before kept
      ////  as a comment)
      // int* const signs = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(static_cast<std::size_t>(R));
      void* place_of_the_view = nullptr;
      int* const signs = ::nico::auto_chunking::integers_in_storage_made_once(static_cast<std::size_t>(R),
                                                                              place_of_the_view);
      for (long i = 0; i < R; i++) signs[i] = stan::math::sign(x.coeff(i));
      return map_t(signs, R);

}

}  // namespace chunked_functions
}  // namespace nico
