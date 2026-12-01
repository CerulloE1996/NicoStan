#pragma once
//// (what each vectorised scalar function's stan/math/prim/fun/<name>.hpp reads to run itself chunk by chunk; defined
////  in functions/elementwise_function_run_by_chunks.hpp, each name's maths in functions/<name>.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>
#include <stdexcept>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (x a plain column of vars of more than min(50, chunk_size) rows, cut, read by chunks)
template <typename T>
bool elementwise_runs_by_chunks(const T& x);
template <typename Of, typename T>
stan::plain_type_t<T> elementwise_by_chunks(const T& x);

//// ---- The same route for a var_value matrix (Stan's var<Matrix>), what each stan/math/rev/fun/<name>.hpp reads in
//// ---- place of its old fixed width of 32 elements (25 Nov); the same structs of functions/<name>.hpp
//// (the plain matrix of the values of a var_value matrix; void for anything else)
template <typename X>
struct values_of_a_var_matrix {

      using type = void;

};
template <typename T>
struct values_of_a_var_matrix<stan::math::var_value<T>> {

      using type = stan::plain_type_t<T>;

};
//// (the result of a function of a pair: the values of a when a is a var_value matrix, else of b; a var, a
////  var_value<double>, is never the matrix)
template <typename A, typename B>
using values_of_the_result_of_a_pair_t = std::conditional_t<
    stan::is_var_matrix<std::decay_t<A>>::value,
    typename values_of_a_var_matrix<std::decay_t<A>>::type,
    typename values_of_a_var_matrix<std::decay_t<B>>::type>;
//// (a var_value matrix of more than min(50, chunk_size) elements, an evaluation running and no chunk running: Rule
////  0's one size test, on the total element count; a view of one above that size is an error naming it)
template <typename T>
bool var_matrix_runs_by_chunks(const T& x);
//// (n numbers of the store of the evaluation made once, for a rev/fun file that holds a piece of work there)
inline double* numbers_in_the_store_of_the_evaluation(const long n);
//// (a var_value result of rows x cols whose values and adjoints are two pieces of the store of the evaluation made
////  once, their places given back; the adjoints zero, the values for the caller to fill chunk by chunk)
template <typename M>
stan::math::var_value<M> var_matrix_in_the_store_of_the_evaluation(const long rows,
                                                                  const long cols,
                                                                  double*& values,
                                                                  double*& adjoints);
//// (cut BL1: a var_value of M over two given pieces of the store, a view, nothing copied; defined in
////  elementwise_function_run_by_chunks.hpp)
template <typename M>
inline stan::math::var_value<M> var_matrix_over_two_stores_of_the_evaluation(double* values,
                                                                           double* adjoints,
                                                                           const long rows,
                                                                           const long cols);
//// (Of: the name's maths, static double value(double x) and static double partial(double x, double value))
template <typename Of, typename T>
stan::math::var_value<stan::plain_type_t<T>> var_matrix_elementwise_by_chunks(const stan::math::var_value<T>& a);
//// (the same test for a pair: one of a and b a var_value matrix, the other a var_value matrix, a plain matrix of
////  numbers of the same size, a var or a number)
template <typename A, typename B>
bool var_matrix_pair_runs_by_chunks(const A& a,
                                    const B& b);
//// (Of: value(a, b), partial_of_a(a, b, value), partial_of_b(a, b, value))
template <typename Of, typename A, typename B>
stan::math::var_value<values_of_the_result_of_a_pair_t<A, B>> var_matrix_elementwise_of_a_pair_by_chunks(const A& a,
                                                                                                         const B& b);
//// (one of a and b a matrix of vars the engine holds in columns or rows, the other any operand the var_value pair route
////  above reads, another such held matrix, or a Map of a plain matrix of numbers, of more than min(50, chunk_size)
////  elements: read through the held reader and the var_value pair route, never made whole; the result, of the caller's
////  plain type Result, held over two stores)
template <typename A, typename B>
inline bool held_matrix_pair_runs_by_chunks(const A& a,
                                            const B& b);
template <typename Result, typename Of, typename A, typename B>
Result held_matrix_elementwise_of_a_pair_by_chunks(const char* name,
                                                   const A& a,
                                                   const B& b);

}  // namespace chunked_functions
}  // namespace nico
