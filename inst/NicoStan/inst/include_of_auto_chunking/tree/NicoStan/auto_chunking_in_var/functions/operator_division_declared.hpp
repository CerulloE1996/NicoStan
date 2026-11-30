#pragma once
//// (what stan/math/rev/core/operator_division.hpp reads to run divide(column, scalar), divide(scalar, column) and
////  divide(column, column) chunk by chunk; defined in functions/operator_division.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (an operand the route takes: a number, a var, a plain column of vars or a plain column of numbers)
template <typename T>
struct is_an_operand_of_the_division_by_chunks
    : std::integral_constant<bool, std::is_arithmetic<std::decay_t<T>>::value
                                       || std::is_same<std::decay_t<T>, stan::math::var>::value
                                       || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                                       || std::is_same<std::decay_t<T>, Eigen::Matrix<double, -1, 1>>::value
                                       || std::is_same<std::decay_t<T>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value> {};
//// (cut DM1: also a data column as stanc gives it, Eigen::Map<Eigen::Matrix<double, -1, 1>>, read in place by
////  operand_of as a plain column of doubles is, as the pair gate takes it)
template <typename T>
struct is_a_column_of_the_division_by_chunks
    : std::integral_constant<bool, std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                                       || std::is_same<std::decay_t<T>, Eigen::Matrix<double, -1, 1>>::value
                                       || std::is_same<std::decay_t<T>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value> {};
//// (a call the route takes: both operands ones it takes, at least one a column)
template <typename T1, typename T2>
struct division_by_chunks_takes
    : std::integral_constant<bool, is_an_operand_of_the_division_by_chunks<T1>::value
                                       && is_an_operand_of_the_division_by_chunks<T2>::value
                                       && (is_a_column_of_the_division_by_chunks<T1>::value
                                           || is_a_column_of_the_division_by_chunks<T2>::value)> {};

//// (Result: Stan's own return type of that divide, promote_scalar_t<var, Mat> / return_var_matrix_t, a column of vars)
template <typename Result, typename T1, typename T2>
Result divide_by_chunks(const T1& dividend,
                        const T2& divisor);

}  // namespace chunked_functions
}  // namespace nico
