#pragma once
//// distance of two columns, either or both of vars, chunk by chunk, A1 (agent 096, 25 Nov, the fix of #3's
//// hand-partials QC and #2's 21:44 ruling): stock stan/math/prim/fun/distance.hpp:48-52 has no partials of its own
//// (real stock has no rev/fun/distance.hpp; #3 checked, 21:49). Its body is check_matching_sizes("distance", ...),
//// then sqrt(squared_distance(x1, x2)). Here the same two Stan calls in stock's order: squared_distance through the
//// tree's chunked route (functions/squared_distance.hpp, whose partials are stock rev/fun/squared_distance.hpp's own
//// vari: 2 (v1 - v2) and -2 (v1 - v2)), then Stan's own sqrt of that one var (rev/fun/sqrt.hpp). No partial of this
//// file's own. Nothing bigger than min(50, chunk_size) is made (the route's stores are the evaluation's, taken once).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/distance_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/squared_distance.hpp>
#include <stan/math/prim/err/check_matching_sizes.hpp>
#include <stan/math/rev/fun/sqrt.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v1, typename T_v2>
stan::math::var distance_by_chunks(const T_v1& v1,
                                   const T_v2& v2) {

      //// (stock distance.hpp:50)
      stan::math::check_matching_sizes("distance", "x1", v1, "x2", v2);
      //// (stock distance.hpp:51: sqrt(squared_distance(x1, x2)), the squared distance through its chunked route)
      return stan::math::sqrt(squared_distance_by_chunks(v1, v2));

}

}  // namespace chunked_functions
}  // namespace nico

//// ---- The route before agent 096's A1 fix (25 Nov), one node with hand partials 2 (v1 - v2) and -2 (v1 - v2):
//// ---- commented out with #if 0, never compiled, not deleted (his rule: never delete).
#if 0
//// distance of two columns, either or both of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/distance.hpp, sqrt(squared_distance(x1,
//// x2)), with squared_distance's own maths of stan/math/rev/fun/squared_distance.hpp (the value the squared norm of
//// v1 - v2 in row order, the partial of v1_i is 2 (v1_i - v2_i) and of v2_i is -2 (v1_i - v2_i), v1's adjoints added
//// before v2's), here one node for the squared distance and then Stan's own sqrt of that one var. The forward runs
//// chunk by chunk over the rows (the calculator's chunk length), writing each column of vars' partial in the store of
//// the evaluation made once; a column of numbers is read in place and has no partials. Nothing bigger than
//// min(50, chunk_size) is made. (copied from functions/dot_product.hpp; the files the use-what-exists hook named were
//// opened: the NicoStan R library's copy of prim/fun/distance.hpp is stock's sqrt(squared_distance) with no chunked
//// route, the others a test, a .stan signature, CUDA's iterator distance and R's dist; agent 032, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/distance_declared.hpp>
#include <stan/math/prim/err/check_matching_sizes.hpp>
#include <stan/math/rev/fun/sqrt.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v1, typename T_v2>
stan::math::var distance_by_chunks(const T_v1& v1,
                                   const T_v2& v2) {

      stan::math::check_matching_sizes("distance", "x1", v1, "x2", v2);
      const long R = static_cast<long>(stan::math::size(v1));
      //// (cut MW2: a row's bytes are its two operands', the calculator's chunk length from them)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_v1>() + bytes_of_a_row_of<T_v2>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: v1, operand 1: v2; each a column of numbers or of vars)
      operand_run_by_chunks o[2] = {operand_of(v1, R), operand_of(v2, R)};
      operand_run_by_chunks& v1_o = o[0];
      operand_run_by_chunks& v2_o = o[1];
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v1_o, v1, s, c);
            fill_the_rows_of(v2_o, v2, s, c);
            //// (Stan's own body on the chunk: (v1_val - v2_val).squaredNorm(), the partial of v1 is 2 diff, of v2 -2 diff)
            const auto x1 = values_of_the_chunk(v1_o, v1, s, c);
            const auto x2 = values_of_the_chunk(v2_o, v2, s, c);
            value += (x1 - x2).matrix().squaredNorm();
            if (v1_o.has_vars) take_the_partials_of_the_chunk(v1_o, s, c, 2.0 * (x1 - x2));
            if (v2_o.has_vars) take_the_partials_of_the_chunk(v2_o, s, c, -2.0 * (x1 - x2));
      }
      //// (stock rev/fun/squared_distance.hpp adds v1's adjoints, then v2's: the node's own order, operand by operand)
      const stan::math::var squared = stan::math::var(new node_of_a_function_run_by_chunks<2>(value, o, R, rows_of_a_chunk));
      //// (Stan's own sqrt of one var, stan/math/prim/fun/distance.hpp: sqrt(squared_distance(x1, x2)))
      return stan::math::sqrt(squared);

}

}  // namespace chunked_functions
}  // namespace nico
#endif  //// (end of the route before agent 096's A1 fix)
