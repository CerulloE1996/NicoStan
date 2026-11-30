#pragma once
//// mean of a column of vars, chunk by chunk, A1 (agent 096, 25 Nov, the fix of #3's hand-partials QC and #2's 21:44
//// ruling): stock stan/math/prim/fun/mean.hpp:23-25 has no partials of its own (real stock has no rev/fun/mean.hpp;
//// #3 checked, 21:49). Its body is check_nonzero_size, then Eigen's a.mean() on the vars, which is
//// Scalar(a.redux(scalar_sum_op)) / Scalar(a.size()): the sum of the rows, then Stan's own operator/(var, var)
//// (rev/core/operator_division.hpp:61-67) by the size as a var. Here, as #2 ordered (21:4x): stock's sum through the
//// tree's chunked sum route (functions/sum.hpp, whose partials are stock rev/fun/sum.hpp's: arena_m.adj() += vi.adj()),
//// then Stan's own operator/(var, var) by var(size), as Eigen's mean writes it. No partial of this file's own.
//// Nothing bigger than min(50, chunk_size) is made (the sum route's store is the evaluation's, taken once).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sum.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>
#include <stan/math/rev/core/operator_division.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var mean_by_chunks(const T_m& m) {

      //// (stock mean.hpp:23)
      stan::math::check_nonzero_size("mean", "m", m);
      //// (Eigen's mean: Scalar(redux(sum)) / Scalar(size); the sum chunk by chunk through the tree's sum route)
      const stan::math::var sum_of_the_rows = sum_by_chunks(m);
      return sum_of_the_rows / stan::math::var(static_cast<double>(m.size()));

}

}  // namespace chunked_functions
}  // namespace nico

//// ---- The route before agent 096's A1 fix (25 Nov), one node with a hand partial 1 / size for every row: commented
//// ---- out with #if 0, never compiled, not deleted (his rule: never delete).
#if 0
//// mean of a column of vars, chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own
//// maths of stan/math/prim/fun/mean.hpp:38-39 (Eigen's a.mean(): the sum of the rows in row order, divided by the
//// size, so the partial of every row is 1 / size), here one node. The forward runs chunk by chunk (chunk_size_of, the
//// one calculator), adding each chunk's sum of values; each row's partial 1 goes in the store of the evaluation made
//// once, then times_every_partial multiplies every partial by 1 / R at the end (no pass). Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var mean_by_chunks(const T_m& m) {

      const long R = static_cast<long>(m.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (the one operand: m, a column of vars)
      operand_run_by_chunks o[1] = {operand_of(m, R)};
      double sum_of_the_rows = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(o[0], m, s, c);
            const auto x = values_of_the_chunk(o[0], m, s, c);
            sum_of_the_rows += x.sum();
            take_the_partials_of_the_chunk(o[0], s, c, 1.0);
      }
      //// (Eigen's mean: the sum divided by the size; the partial of every row 1 / size)
      const double value = sum_of_the_rows / static_cast<double>(R);
      times_every_partial(o, 1.0 / static_cast<double>(R));
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
#endif  //// (end of the route before agent 096's A1 fix)
