#pragma once
//// (what stan/math/rev/fun/multiply.hpp reads to run a product of var_value matrices chunk by chunk; defined in
////  functions/multiply.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace nico {
namespace chunked_functions {

struct multiply_run_by_chunks;

//// (an operand of a product run by chunks: a var_value of a plain matrix, or a plain matrix of numbers)
template <typename X>
constexpr bool is_an_operand_of_a_product() {

      using D = std::decay_t<X>;
      if constexpr (stan::is_var_matrix<D>::value) {
            return std::is_same<D, stan::math::var_value<typename values_of_a_var_matrix<D>::type>>::value;
      } else if constexpr (stan::is_eigen<D>::value) {
            //// (a plain matrix of numbers, or an arena_matrix of numbers, one contiguous block: a var_value's values.
            ////  Cut MP1: also a Map of a plain column-major matrix (or vector) of numbers with the default stride, as stanc
            ////  passes data, one contiguous block read through x.data() as a plain matrix is)
            constexpr bool column_major_or_a_vector
                = !static_cast<bool>(stan::plain_type_t<D>::IsRowMajor && stan::plain_type_t<D>::RowsAtCompileTime != 1);
            return std::is_arithmetic<stan::value_type_t<D>>::value
                   && (std::is_same<D, stan::plain_type_t<D>>::value
                       || std::is_same<D, stan::math::arena_matrix<stan::plain_type_t<D>>>::value
                       || (column_major_or_a_vector
                           && (std::is_same<D, Eigen::Map<stan::plain_type_t<D>>>::value
                               || std::is_same<D, Eigen::Map<const stan::plain_type_t<D>>>::value)));
      } else {
            return false;
      }

}
//// (the plain values of an operand, a var_value's or a matrix of numbers')
template <typename X>
using values_of_an_operand_t = std::conditional_t<stan::is_var_matrix<std::decay_t<X>>::value,
                                                  typename values_of_a_var_matrix<std::decay_t<X>>::type,
                                                  stan::plain_type_t<std::decay_t<X>>>;
//// (the result of A B: Stan's own product type of the two operands' values)
template <typename A, typename B>
using values_of_a_product_t = stan::plain_type_t<decltype(std::declval<const values_of_an_operand_t<A>&>()
                                                          * std::declval<const values_of_an_operand_t<B>&>())>;

template <typename A, typename B>
bool product_runs_by_chunks(const A& a,
                            const B& b);
template <typename A, typename B>
stan::math::var_value<values_of_a_product_t<A, B>> product_by_chunks(const A& a,
                                                                       const B& b);
template <typename A, typename B>
stan::math::var var_matrix_dot_product_by_chunks(const A& a,
                                      const B& b);
//// (agent 087, 25 Nov, #2's order, the gap agent 090 found: a product whose operands are a plain matrix of vars on
////  either side, with the other a plain matrix of vars or of numbers; the result is stock's plain matrix of vars, held
////  over the two stores of the evaluation. Defined in functions/multiply.hpp)
template <typename X>
constexpr bool is_a_plain_matrix_of_vars_of_a_product() {

      using D = std::decay_t<X>;
      if constexpr (stan::is_eigen<D>::value && !stan::is_var_matrix<D>::value) {
            //// (a plain, column-major matrix, column or row of vars of run-time sizes: the shapes the result held over
            ////  the two stores takes, rearrangement_run_by_chunks.hpp result_held_over_the_two_stores)
            return std::is_same<stan::value_type_t<D>, stan::math::var>::value
                   && std::is_same<D, stan::plain_type_t<D>>::value
                   && !static_cast<bool>(D::IsRowMajor && D::RowsAtCompileTime != 1)
                   && (D::RowsAtCompileTime == -1 || D::RowsAtCompileTime == 1)
                   && (D::ColsAtCompileTime == -1 || D::ColsAtCompileTime == 1);
      } else {
            return false;
      }

}
template <typename A, typename B>
constexpr bool a_product_of_plain_matrices_of_vars_takes() {

      return (is_a_plain_matrix_of_vars_of_a_product<A>() || is_a_plain_matrix_of_vars_of_a_product<B>())
             && (is_a_plain_matrix_of_vars_of_a_product<A>()
                 || (is_an_operand_of_a_product<A>() && !stan::is_var_matrix<std::decay_t<A>>::value))
             && (is_a_plain_matrix_of_vars_of_a_product<B>()
                 || (is_an_operand_of_a_product<B>() && !stan::is_var_matrix<std::decay_t<B>>::value));

}
template <typename A, typename B>
bool product_of_plain_matrices_of_vars_runs_by_chunks(const A& a,
                                                      const B& b);
template <typename A, typename B>
stan::plain_type_t<decltype(std::declval<const A&>() * std::declval<const B&>())>
product_of_plain_matrices_of_vars_by_chunks(const A& a,
                                            const B& b);
//// (agent 087, 25 Nov: tcrossprod, defined in functions/multiply.hpp; of numbers the K x K result is a view of the
////  storage made once; of vars a var_value, or a plain matrix of vars held over the two stores of the evaluation)
//// (agent 087, 25 Nov: tcrossprod's declarations moved to functions/tcrossprod_declared.hpp, #2's ruling 4)
// template <typename T>
// constexpr bool tcrossprod_takes();
// template <typename M, typename T>
// Eigen::Map<M> tcrossprod_of_numbers_by_chunks(const T& x);
// template <typename T>
// auto tcrossprod_of_vars_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
