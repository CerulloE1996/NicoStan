#pragma once
//// divide of a column and a scalar, of a scalar and a column, or of two columns (vars or numbers, at least one of vars),
//// chunk by chunk: Stan's own maths of stan/math/rev/core/operator_division.hpp, term for term on each chunk:
////  divide(m, c)   (:126-155): inv_c = 1 / c, res = inv_c * m; reverse c.adj -= sum(inv_c * res.adj * res.val) and
////                 m.adj += inv_c * res.adj, so the partials are inv_c (m) and -inv_c * res (c), c's first;
////  divide(c, m)   (:170-199): inv_m = 1 / m, res = c * inv_m; reverse m.adj -= inv_m * res.adj * res.val and
////                 c.adj += sum(inv_m * res.adj), so the partials are -inv_m * res (m) and inv_m (c), m's first;
////  divide(m1, m2) (:215-252): inv_m2 = 1 / m2, res = inv_m2 * m1; reverse m1.adj += inv_m2 * res.adj and
////                 m2.adj -= inv_m2 * res.adj * res.val, so the partials are inv_m2 (m1) and -inv_m2 * res (m2), m1's first.
//// The result's values, its adjoints and each element's partial sit in the store of the evaluation made once
//// (numbers_of_the_evaluation); inv_m is held in a workspace_of_a_chunk (stock's to_arena of it, one chunk long). The
//// result is a vector the engine holds over its values and adjoints (hold_an_arena_column_with_adjoints, as
//// functions/elementwise_function_run_by_chunks.hpp does), and one node (node_of_an_elementwise_result_run_by_chunks,
//// functions/elementwise_of_var_value_matrices.hpp) adds the result's adjoint times each partial into each operand,
//// chunk by chunk, in stock's order of the operands.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_of_var_value_matrices.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_division_declared.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

template <typename Result, typename T1, typename T2>
Result divide_by_chunks(const T1& dividend,
                        const T2& divisor) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool first_is_a_column = is_a_column_of_the_division_by_chunks<T1>::value;
      constexpr bool second_is_a_column = is_a_column_of_the_division_by_chunks<T2>::value;
      long R = 0;
      if constexpr (first_is_a_column) {
            R = static_cast<long>(dividend.size());
      } else {
            R = static_cast<long>(divisor.size());
      }
      //// (the bytes of an element: each operand's, bytes_of_a_row_of (operands_of_a_function_run_by_chunks.hpp:713), and
      ////  the result's value and adjoint, 16, as elementwise_function_run_by_chunks.hpp:74)
      const long rows_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T1>() + bytes_of_a_row_of<T2>() + 16);
      operand_run_by_chunks o[2] = {operand_of(dividend, R), operand_of(divisor, R)};
      //// (a scalar var: its partial one an element in the store of the evaluation, summed by the node's reverse,
      ////  reverse_of_one_elementwise_operand)
      if (o[0].has_vars && !o[0].is_a_column) o[0].partials = ac::numbers_of_the_evaluation(R);
      //// (cut DV2: a scalar divisor, divide(m, c), keeps no store of R: its partials are read from the result's own
      ////  values after the chunks, below)
      double* const values = ac::numbers_of_the_evaluation(R);
      double* const adjoints = ac::numbers_of_the_evaluation(R);
      workspace_of_a_chunk w_inv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(o[0], dividend, s, n);
            fill_the_rows_of(o[1], divisor, s, n);
            const auto m1 = values_of_the_chunk(o[0], dividend, s, n);
            const auto m2 = values_of_the_chunk(o[1], divisor, s, n);
            if constexpr (first_is_a_column && !second_is_a_column) {
                  //// (divide(m, c), :126-155)
                  const double inv_c = 1.0 / m2;
                  partials_of_a_chunk(values + s, n) = inv_c * m1;
                  store_the_partials_of_the_chunk(o[0], s, n, inv_c);
            } else if constexpr (!first_is_a_column && second_is_a_column) {
                  //// (divide(c, m), :170-199)
                  const auto inv_m = w_inv.hold(m2.inverse(), n);
                  partials_of_a_chunk(values + s, n) = m1 * inv_m;
                  const array_of_a_chunk res(values + s, n);
                  store_the_partials_of_the_chunk(o[1], s, n, -inv_m * res);
                  store_the_partials_of_the_chunk(o[0], s, n, inv_m);
            } else {
                  //// (divide(m1, m2), :215-252)
                  const auto inv_m2 = w_inv.hold(m2.inverse(), n);
                  partials_of_a_chunk(values + s, n) = inv_m2 * m1;
                  const array_of_a_chunk res(values + s, n);
                  store_the_partials_of_the_chunk(o[0], s, n, inv_m2);
                  store_the_partials_of_the_chunk(o[1], s, n, -inv_m2 * res);
            }
            partials_of_a_chunk(adjoints + s, n).setZero();
      }
      //// (cut DV2: divide(m, c)'s c, Stan's own c.adj -= sum(inv_c * res.adj * res.val), rev/core/operator_division.hpp
      ////  :126-155: its partials the result's values, already held, times -inv_c once, so the node's scalar sum
      ////  (elementwise_of_var_value_matrices.hpp, reverse_of_one_elementwise_operand) gives that term with no store of R)
      if constexpr (first_is_a_column && !second_is_a_column) {
            if (o[1].has_vars) {
                  o[1].partials = values;
                  o[1].factor_of_the_partials = -(1.0 / o[1].number);
            }
      }
      //// (stock's order of the operands in its reverse: c before m in divide(m, c), m before c in divide(c, m), m1
      ////  before m2 in divide(m1, m2))
      const operand_run_by_chunks none;
      if constexpr (first_is_a_column && second_is_a_column) {
            (void)(new node_of_an_elementwise_result_run_by_chunks(o[0], o[1], none, adjoints, R, rows_of_a_chunk));
      } else {
            (void)(new node_of_an_elementwise_result_run_by_chunks(o[1], o[0], none, adjoints, R, rows_of_a_chunk));
      }
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints)
      Result result;
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, R, 1), R);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
