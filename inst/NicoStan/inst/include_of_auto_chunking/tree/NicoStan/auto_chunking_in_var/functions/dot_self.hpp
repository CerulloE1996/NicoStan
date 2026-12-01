#pragma once
//// dot_self of a column of vars, chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/rev/fun/dot_self.hpp (the value the sum of v_i * v_i in row order, the
//// partial of row i 2 v_i), here one node. The forward runs chunk by chunk over the rows (the calculator's chunk
//// length), adding each row's square to the value and writing 2 v_i as its partial in the store of the evaluation
//// made once; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v>
stan::math::var dot_self_by_chunks(const T_v& v) {

      const long R = static_cast<long>(stan::math::size(v));
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      //// (operand 0: v, a column of vars)
      //// (#3 26 Nov 09:3x: the partial of row i is 2 v_i, taken in the reverse from v_i itself (kind 2, factor 2),
      ////  as stock's callback arena_v.adj() += 2.0 * res.adj() * arena_v.val(); no partials stored, written or read)
      operand_run_by_chunks o[1] = {operand_of(v, R, 2)};
      operand_run_by_chunks& v_o = o[0];
      v_o.factor_of_the_partials = 2.0;
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            //// (cut DS1: stock's own body, rev/fun/dot_self.hpp: res_val += v_i.val() * v_i.val() in row order, each value
            ////  read once where it is; before, the chunk's values copied into a room and summed by squaredNorm(), kept)
            // const auto x = values_of_the_chunk(v_o, v, s, c);
            // value += x.matrix().squaredNorm();
            for (long i = s; i < s + c; i++) {
                  const double v_i = v_o.value(i);
                  value += v_i * v_i;
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
