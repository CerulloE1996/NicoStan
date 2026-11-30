#pragma once
//// (the kinds of K x K matrix the rows of b are solved through, functions/rows_solved_through_a_matrix_held_once.hpp,
////  agent 101, 25 Nov: a symmetric factor held once (LLT / LDLT, 089's held factor), or A's lower / upper triangle)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

enum class matrix_held_for_rows : int { symmetric_factor = 0, lower_triangle = 1, upper_triangle = 2 };

//// (the result a route gives for stock's return type Plain: vars, Plain itself, holding no rows of its own; numbers, a
////  view of them in the storage made once, as functions/draws_of_an_rng_in_storage_made_once.hpp gives them)
template <typename Plain>
using result_of_rows_solved_t = std::conditional_t<std::is_same<typename Plain::Scalar, double>::value,
                                                   Eigen::Map<Plain>,
                                                   Plain>;

//// (the operand types the routes take: a plain matrix, or a row, of numbers or vars, column-major; a type test only)
template <typename T>
constexpr bool is_an_operand_of_rows_solved() {

      using D = std::decay_t<T>;
      return std::is_same<D, Eigen::Matrix<double, -1, -1>>::value
             || std::is_same<D, Eigen::Matrix<stan::math::var, -1, -1>>::value
             || std::is_same<D, Eigen::Matrix<double, 1, -1>>::value
             || std::is_same<D, Eigen::Matrix<stan::math::var, 1, -1>>::value;

}

//// (the gate's element count: the larger of the result's R K and A's K K)
inline long elements_of_rows_solved(const long R,
                                    const long K) {

      return std::max(R * K, K * K);

}

//// (an operand read in place: a plain Eigen matrix or row of numbers or vars, not one the engine holds in columns, in
////  rows, or as one operation)
template <typename T>
inline bool is_read_in_place_by_rows(const T& x) {

      using D = std::decay_t<T>;
      if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, -1>>::value) {
            using matrix_storage = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const matrix_storage&>(x);
            return !st.nico_in_columns() && !st.nico_in_rows();
      } else if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& st = reinterpret_cast<const row_storage&>(x);
            return !st.nico_holds_an_operation() && !st.nico_waits() && !st.nico_is_a_nuisance_row();
      } else {
            (void)x;
            return true;
      }

}

}  // namespace chunked_functions
}  // namespace nico
