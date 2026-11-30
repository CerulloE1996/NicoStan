#pragma once
//// divide_columns of N columns of D rows by a std::vector of D divisors, chunk by chunk, A1 (agent 096, 25 Nov, the
//// fix of #3's hand-partials QC and #2's 21:44 ruling): stock stan/math/prim/fun/divide_columns.hpp:22-40 has no
//// partials of its own (real stock has no rev/fun/divide_columns.hpp; #3 checked, 21:49). Its body, column n after
//// column n - 1: check_size_match("divide_columns", "x dimension", x[n].size(), "vector", D), then
//// out[n] = x[n].array() / v_vec.array(), the elementwise division of column n by the divisors. Here the same, column
//// after column, each column's division through the tree's chunked route of Stan's own elementwise division,
//// elt_divide (rev/fun/elt_divide.hpp, its own reverse_pass_callback: m1.adj += ret.adj / m2, m2.adj -= ret.val *
//// ret.adj / m2; the pair route functions/elementwise_function_of_a_pair_run_by_chunks.hpp with
//// elt_divide_run_by_chunks, functions/elt_divide_declared.hpp), which reads x[n] and the std::vector of divisors in
//// place chunk by chunk. No partial of this file's own. Each out[n] is the route's result, a vector the engine holds
//// over values and adjoints in the store of the evaluation made once (no rows of its own), moved into stock's own out.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_divide_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/divide_columns_declared.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_v>
void divide_columns_by_chunks(const std::vector<Eigen::Matrix<T_x, -1, 1>>& x,
                              const std::vector<T_v>& vec,
                              std::vector<Eigen::Matrix<stan::math::var, -1, 1>>& out) {

      const long N = static_cast<long>(x.size());
      for (long n = 0; n < N; n++) {
            //// (stock divide_columns.hpp:36-37)
            stan::math::check_size_match("divide_columns", "x dimension", x[n].size(), "vector", vec.size());
            //// (stock divide_columns.hpp:38: x[n].array() / v_vec.array(), Stan's elementwise division, chunk by chunk)
            out[n] = elementwise_of_a_pair_by_chunks<elt_divide_run_by_chunks, Eigen::Matrix<stan::math::var, -1, 1>>(
                x[n], vec);
      }

}

}  // namespace chunked_functions
}  // namespace nico

//// ---- The route before agent 096's A1 fix (25 Nov), one elementwise node a column with hand partials 1 / v and
//// ---- -(x / v) / v: commented out with #if 0, never compiled, not deleted (his rule: never delete).
#if 0
//// divide_columns of N columns of D rows by a std::vector of D divisors, chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/divide_columns.hpp
//// (out[n] = x[n].array() / v_vec.array(), the sizes checked as stock checks them, column n after column n - 1), whose
//// reverse is Stan's own division of vars (rev/core/operator_division.hpp: the partial of x is 1 / v, of v is
//// -(x / v) / v). Each column is one elementwise node over the store of the evaluation made once: the forward runs the
//// calculator's chunks of rows, the result's values and adjoints in the store, the partials in the operands' stores;
//// each column of out (stock's own result, made by stock's own line) holds no rows of its own (cumulative_sum.hpp's
//// held column). Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_of_var_value_matrices.hpp>
#include <NicoStan/auto_chunking_in_var/functions/divide_columns_declared.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <algorithm>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_v>
void divide_columns_by_chunks(const std::vector<Eigen::Matrix<T_x, -1, 1>>& x,
                              const std::vector<T_v>& vec,
                              std::vector<Eigen::Matrix<stan::math::var, -1, 1>>& out) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(x.size());
      const long D = static_cast<long>(vec.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(D, bytes_of_a_row_of<Eigen::Matrix<T_x, -1, 1>>()
                                                                            + bytes_of_a_row_of<std::vector<T_v>>());
      const operand_run_by_chunks none;
      for (long c = 0; c < N; c++) {
            stan::math::check_size_match("divide_columns", "x dimension", x[c].size(), "vector", vec.size());
            operand_run_by_chunks o[2] = {operand_of(x[c], D), operand_of(vec, D)};
            operand_run_by_chunks& x_o = o[0];
            operand_run_by_chunks& v_o = o[1];
            double* const result_values = ac::numbers_of_the_evaluation(D);
            double* const result_adjoints = ac::numbers_of_the_evaluation(D);
            for (long s = 0; s < D; s += rows_of_a_chunk) {
                  const long m = std::min(D - s, rows_of_a_chunk);
                  fill_the_rows_of(x_o, x[c], s, m);
                  fill_the_rows_of(v_o, vec, s, m);
                  //// (Stan's own body on the chunk: x[n].array() / v_vec.array())
                  const auto x_of_the_chunk = values_of_the_chunk(x_o, x[c], s, m);
                  const auto v_of_the_chunk = values_of_the_chunk(v_o, vec, s, m);
                  partials_of_a_chunk(result_values + s, m) = x_of_the_chunk / v_of_the_chunk;
                  partials_of_a_chunk(result_adjoints + s, m).setZero();
                  const array_of_a_chunk value_of_the_chunk(result_values + s, m);
                  if (x_o.has_vars) take_the_partials_of_the_chunk(x_o, s, m, 1.0 / v_of_the_chunk);
                  if (v_o.has_vars) take_the_partials_of_the_chunk(v_o, s, m, -value_of_the_chunk / v_of_the_chunk);
            }
            (void)(new node_of_an_elementwise_result_run_by_chunks(x_o, v_o, none, result_adjoints, D, rows_of_a_chunk));
            ac::storage_of(out[c]).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, D, 1),
                                             D);
      }

}

}  // namespace chunked_functions
}  // namespace nico
#endif  //// (end of the route before agent 096's A1 fix)
