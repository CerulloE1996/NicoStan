#pragma once
//// to_var of numbers (a column, a row vector, a matrix or a std::vector of numbers), chunk by chunk (the one design, his
//// BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562; agent 088, 25 Nov): Stan's own body of
//// stan/math/rev/fun/to_var.hpp makes one new var for each number (var_vector[n] = v[n], or vector_v v_v = v), a vari of
//// that value whose adjoint goes nowhere (no chain). Here the values (Stan's own numbers, copied chunk by chunk) and the
//// zero adjoints sit in two pieces of the store of the evaluation made once, and the result is the engine's vector
//// held over them (hold_an_arena_column_with_adjoints; a row vector as the transpose of that column, a matrix by
//// hold_a_matrix_over_two_stores_of_the_evaluation, a std::vector by make_a_held_op_array, as
//// functions/from_var_value.hpp and functions/rearrangement_run_by_chunks.hpp give theirs), so no var is made per
//// element. No node: stock's vars have no reverse.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_var_declared.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename Result, typename T>
Result to_var_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, bytes_of_a_row_of<Result>());
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      const double* const numbers = x.data();
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long len = std::min(n - s, rows_of_a_chunk);
            //// (Stan's own: each new var takes its number's value; its adjoint starts at zero)
            for (long i = s; i < s + len; i++) {
                  values[i] = numbers[i];
                  adjoints[i] = 0.0;
            }
      }
      if constexpr (std::is_same<Result, std::vector<stan::math::var>>::value) {
            return ac::make_a_held_op_array(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
      } else if constexpr (std::is_same<Result, ac::var_vector>::value) {
            Result result;
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            return result;
      } else if constexpr (Result::RowsAtCompileTime == 1) {
            //// (a row vector: the engine's transpose of the column held over the same two stores)
            ac::var_vector column;
            ac::storage_of(column).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            return Result(stan::math::transpose(column));
      } else {
            Result result;
            hold_a_matrix_over_two_stores_of_the_evaluation(result, values, adjoints, static_cast<long>(x.rows()),
                                                            static_cast<long>(x.cols()));
            return result;
      }

}

}  // namespace chunked_functions
}  // namespace nico
