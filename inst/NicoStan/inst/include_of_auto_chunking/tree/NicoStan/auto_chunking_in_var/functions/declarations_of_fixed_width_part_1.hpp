#pragma once
//// The functions of the fixed-width part 1 (the old route with a chunk width of 32 removed, 25 Nov) that run chunk by
//// chunk in a file of their own (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared
//// here, included by each function's own rev/fun file after Stan's includes; each defined in functions/<name>.hpp, all
//// of them included after the engine by functions/included_by_fixed_width_part_1.hpp.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>

namespace nico {
namespace chunked_functions {

//// (fill of a var_value matrix: its old values kept in the store of the evaluation for the reverse, chunk by chunk)
template <typename VarMat, typename S>
inline void fill_by_chunks(VarMat& x,
                           const S& y);
//// (from_var_value of a var_value column vector or matrix: the result, of Stan's type promote_scalar_t<var, the
////  value type>, holds no rows of its own: a handle onto the engine's operations over two stores of the evaluation)
template <typename T>
using result_of_from_var_value_t = stan::math::promote_scalar_t<stan::math::var, typename T::value_type>;
//// (a column vector, a row vector or a matrix of dynamic sizes, at compile time: a column or a matrix the engine
////  holds over two stores, a row vector the engine's transpose of such a column)
template <typename T>
struct from_var_value_has_a_chunked_route
    : std::integral_constant<bool, (T::RowsAtCompileTime == -1
                                    && (T::ColsAtCompileTime == 1 || T::ColsAtCompileTime == -1))
                                       || (T::RowsAtCompileTime == 1 && T::ColsAtCompileTime == -1)> {};
template <typename T>
inline bool from_var_value_runs_by_chunks(const T& a);
template <typename T>
inline result_of_from_var_value_t<T> from_var_value_by_chunks(const T& a);

//// (the operands the elementwise route of var_value matrices takes: a var_value of a plain matrix (its values and
////  adjoints, one block each), a plain matrix of numbers, a number or a var; anything else takes Stan's own body,
////  stopped above min(50, chunk_size) elements)
template <typename T, typename = void>
struct is_a_var_value_of_a_plain_matrix : std::false_type {};
template <typename T>
struct is_a_var_value_of_a_plain_matrix<T, std::enable_if_t<stan::is_var_matrix<std::decay_t<T>>::value>>
    : std::is_same<typename std::decay_t<T>::value_type, stan::plain_type_t<typename std::decay_t<T>::value_type>> {};
template <typename T, typename = void>
struct is_a_plain_matrix_of_numbers : std::false_type {};
template <typename T>
struct is_a_plain_matrix_of_numbers<T, std::enable_if_t<stan::is_eigen<std::decay_t<T>>::value>>
    : std::integral_constant<bool, std::is_arithmetic<stan::scalar_type_t<std::decay_t<T>>>::value
                                       && (std::is_same<std::decay_t<T>, stan::plain_type_t<std::decay_t<T>>>::value
                                           || (!static_cast<bool>(stan::plain_type_t<std::decay_t<T>>::IsRowMajor
                                                                  && stan::plain_type_t<std::decay_t<T>>::RowsAtCompileTime != 1)
                                               && (std::is_same<std::decay_t<T>, Eigen::Map<stan::plain_type_t<std::decay_t<T>>>>::value
                                                   || std::is_same<std::decay_t<T>,
                                                                   Eigen::Map<const stan::plain_type_t<std::decay_t<T>>>>::value)))> {};
//// (cut EM1: also a Map of a plain column-major matrix or vector of numbers with the default stride, as stanc passes
////  data, one contiguous block read through x.data() at elementwise_of_var_value_matrices.hpp :39, as a plain matrix is)
template <typename T>
struct is_an_operand_of_the_var_value_route
    : std::integral_constant<bool, std::is_arithmetic<std::decay_t<T>>::value
                                       || std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value
                                       || is_a_var_value_of_a_plain_matrix<T>::value
                                       || is_a_plain_matrix_of_numbers<T>::value> {};
//// (a call of the elementwise route: every operand one it takes, at least one a var_value of a plain matrix)
template <typename... T>
struct elementwise_of_var_values_takes
    : std::integral_constant<bool, (is_an_operand_of_the_var_value_route<T>::value && ...)
                                       && (is_a_var_value_of_a_plain_matrix<T>::value || ...)> {};
template <typename M, typename T1, typename T2>
inline stan::math::var_value<M> elt_multiply_of_var_values(const T1& m1,
                                                           const T2& m2);
template <typename M, typename T1, typename T2>
inline stan::math::var_value<M> elt_divide_of_var_values(const T1& m1,
                                                         const T2& m2);
template <typename M, typename T1, typename T2, typename T3>
inline stan::math::var_value<M> fma_of_var_values(const T1& x,
                                                  const T2& y,
                                                  const T3& z);

//// (the symmetric eigen functions and inverse of a square matrix of vars: a plain matrix of vars holding its own vars,
////  or a var_value of a plain matrix; the factor, the results and the reverse's pieces in the store of the evaluation)
template <typename T>
inline bool square_matrix_runs_by_chunks(const T& m);
template <typename T>
inline stan::return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T> eigenvalues_sym_by_chunks(const T& m);
template <typename T>
inline stan::return_var_matrix_t<T> eigenvectors_sym_by_chunks(const T& m);
template <typename T>
inline std::tuple<stan::return_var_matrix_t<T>, stan::return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T>>
eigendecompose_sym_by_chunks(const T& m);
template <typename T>
inline stan::return_var_matrix_t<T> inverse_by_chunks(const T& m);

}  // namespace chunked_functions
}  // namespace nico
