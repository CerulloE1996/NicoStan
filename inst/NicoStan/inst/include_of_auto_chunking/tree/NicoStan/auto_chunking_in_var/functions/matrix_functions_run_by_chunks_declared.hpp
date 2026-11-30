#pragma once
//// (what the rev/fun files of the matrix functions read to run a var_value matrix chunk by chunk: mdivide_left,
////  mdivide_left_spd, mdivide_left_tri, mdivide_left_ldlt, log_determinant, log_determinant_spd, log_determinant_ldlt,
////  matrix_power, multiply_lower_tri_self_transpose; defined in functions/matrix_functions_run_by_chunks.hpp)
#include <NicoStan/auto_chunking_in_var/functions/multiply_declared.hpp>
#include <stdexcept>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (the kind of the square matrix a left division or a log determinant reads: a general one (LU), a symmetric
////  positive definite one (LLT for a division, LDLT for a log determinant), a lower or an upper triangle)
constexpr int general_square_matrix = 0;
constexpr int symmetric_positive_definite_matrix = 1;
constexpr int lower_triangle = 2;
constexpr int upper_triangle = 3;

//// (both operands of these functions: a var_value of a plain matrix, or a plain (or arena) matrix of numbers, one of
////  them a var_value)
template <typename A, typename B>
constexpr bool both_are_operands_of_a_matrix_function() {

      return (stan::is_var_matrix<std::decay_t<A>>::value || stan::is_var_matrix<std::decay_t<B>>::value)
             && is_an_operand_of_a_product<A>() && is_an_operand_of_a_product<B>();

}

//// (A^{-1} B has the shape of B: Stan's own plain_type_t<decltype(value_of(A) * value_of(B))> for a square A)
template <typename A, typename B>
stan::math::var_value<values_of_an_operand_t<B>> left_division_by_chunks(const A& a,
                                                                         const B& b,
                                                                         const int kind);
template <typename F, typename B>
stan::math::var_value<values_of_an_operand_t<B>> left_division_of_a_factor_by_chunks(F& factor,
                                                                                     const B& b);
template <typename A>
stan::math::var log_determinant_by_chunks(const A& a,
                                          const int kind);
template <typename F>
stan::math::var log_determinant_of_a_factor_by_chunks(F& factor);
template <typename A>
stan::math::var_value<values_of_an_operand_t<A>> matrix_power_by_chunks(const A& a,
                                                                        const int n);
template <typename A>
stan::math::var_value<values_of_an_operand_t<A>> multiply_lower_tri_self_transpose_by_chunks(const A& a);

}  // namespace chunked_functions
}  // namespace nico
