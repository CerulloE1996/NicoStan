#pragma once
//// The functions of open rows batch 1 (25 Nov) put on the one route (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): declared here, included by each function's own Stan Math file after Stan's includes, beside the shared
//// declarations; each defined in functions/<name>.hpp, all of them included after the engine by
//// functions/included_by_open_rows_batch_1.hpp.
////
//// The rearrangements (select, sort_asc, sort_desc, sub_col, sub_row, symmetrize_from_lower_tri,
//// symmetrize_from_upper_tri, tail, to_array_1d, to_matrix, to_row_vector, to_vector, transpose, vec_concat): each
//// element of the result is one element of an operand (Stan's own copy); one route,
//// functions/rearrangement_run_by_chunks.hpp, and each name's own file gives which element (its index map). The
//// result holds no element of its own: a handle onto the two stores of the evaluation (values, adjoints).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/prim/meta.hpp>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (a result the route holds over the two stores of the evaluation: a plain column, row or matrix of vars, an Eigen
////  array of vars, or a std::vector of vars)
template <typename R>
struct a_rearrangement_holds {

      using D = std::decay_t<R>;
      using V = stan::math::var_value<double>;
      static constexpr bool value = std::is_same<D, Eigen::Matrix<V, -1, 1>>::value
                                    || std::is_same<D, Eigen::Matrix<V, 1, -1>>::value
                                    || std::is_same<D, Eigen::Matrix<V, -1, -1>>::value
                                    || std::is_same<D, Eigen::Array<V, -1, 1>>::value
                                    || std::is_same<D, Eigen::Array<V, 1, -1>>::value
                                    || std::is_same<D, Eigen::Array<V, -1, -1>>::value
                                    || std::is_same<D, std::vector<V>>::value;

};
//// (an operand the route reads: a number or a var; a plain Eigen column, row, matrix or array of numbers or vars
////  (column-major, or a row); a std::vector of numbers or vars; a plain var_value matrix)
template <typename E, bool = stan::is_eigen<E>::value>
struct a_rearrangement_reads_a_plain_eigen : std::false_type {};
template <typename E>
struct a_rearrangement_reads_a_plain_eigen<E, true>
    : std::integral_constant<bool, std::is_same<E, typename E::PlainObject>::value
                                       && (std::is_same<typename E::Scalar, double>::value
                                           || std::is_same<typename E::Scalar, stan::math::var>::value)
                                       && !(static_cast<bool>(E::IsRowMajor) && E::RowsAtCompileTime != 1)> {};
template <typename E, bool = stan::is_var_matrix<E>::value>
struct a_rearrangement_reads_a_plain_var_value : std::false_type {};
template <typename E>
struct a_rearrangement_reads_a_plain_var_value<E, true>
    : std::integral_constant<bool, std::is_same<typename E::value_type,
                                                stan::plain_type_t<typename E::value_type>>::value
                                       && !(static_cast<bool>(E::value_type::IsRowMajor)
                                            && E::value_type::RowsAtCompileTime != 1)> {};
template <typename X>
struct a_rearrangement_reads {

      using D = std::decay_t<X>;
      static constexpr bool value = std::is_same<D, double>::value || std::is_same<D, stan::math::var>::value
                                    || a_rearrangement_reads_a_plain_eigen<D>::value
                                    || a_rearrangement_reads_a_plain_var_value<D>::value
                                    || std::is_same<D, std::vector<double>>::value
                                    || std::is_same<D, std::vector<stan::math::var>>::value;

};
//// (the result is held and every operand is read: the route may be taken, and its run-time test decides)
template <typename R, typename... X>
struct a_rearrangement_takes {

      static constexpr bool value = a_rearrangement_holds<R>::value && (a_rearrangement_reads<X>::value && ...);

};
//// (the operand's elements can be read chunk by chunk: a number, a var, numbers, a var_value, a plain buffer of vars,
////  a read of the nuisance block or of the parameters, or a vector another function run by chunks holds over its
////  stores; a vector or matrix the engine holds for another operation is left to the engine's route)
template <typename X>
bool a_rearrangement_reads_by_chunks(const X& x);
//// (n elements of the result, more than min(50, chunk_size), in an evaluation; every operand read by chunks)
template <typename... X>
bool rearrangement_runs_by_chunks(const long n,
                                  const X&... x);

//// The entries of each name's own file
template <typename R, typename X>
R copy_by_chunks(const X& x,
                 const long rows,
                 const long cols);
//// (cut TM2: the result held over two stores of the evaluation, defined in rearrangement_run_by_chunks.hpp; for
////  to_matrix's reshape of a column held as one arena column with adjoints)
template <typename R>
inline R result_held_over_the_two_stores(double* values,
                                         double* adjoints,
                                         const long rows,
                                         const long cols);
//// (cut TM2b: x, a column of vars, held as ONE arena column with adjoints at stride 1 of x.size() == m n elements, with
////  more than one chunk; on true, values and adjoints are its two stores. Defined in rearrangement_run_by_chunks.hpp)
template <typename X>
inline bool a_column_held_as_one_arena_column_with_adjoints(const X& x,
                                                            const long m,
                                                            const long n,
                                                            double*& values,
                                                            double*& adjoints);
template <typename R, typename S>
R broadcast_by_chunks(const S& scalar,
                      const long rows,
                      const long cols);
template <typename R, typename C, typename A, typename B>
R select_elementwise_by_chunks(const C& c,
                               const A& a,
                               const B& b);
template <bool Ascending, typename R, typename X>
R sort_by_chunks(const X& x);
template <typename R, typename X>
R sub_col_by_chunks(const X& m,
                    const long i,
                    const long j,
                    const long nrows);
template <typename R, typename X>
R sub_row_by_chunks(const X& m,
                    const long i,
                    const long j,
                    const long ncols);
template <bool Lower, typename R, typename X>
R symmetrize_by_chunks(const X& m);
template <typename R, typename X>
R tail_by_chunks(const X& v,
                 const long n);
template <typename R, typename X>
R transpose_by_chunks(const X& m);
template <typename R, typename X>
R to_matrix_in_rows_by_chunks(const X& x,
                              const long m,
                              const long n);
//// (an array of rows, each a plain std::vector or row of numbers or vars: every row read by chunks)
template <typename T>
bool rows_of_an_array_are_read_by_chunks(const T& x);
template <typename R, typename T>
R to_matrix_of_rows_by_chunks(const T& x);
template <typename R, typename T>
R to_array_1d_of_rows_by_chunks(const T& x);
template <typename R, typename... V>
R vec_concat_by_chunks(const V&... v);

//// softmax of a column of vars or of a var_value column (functions/softmax.hpp)
template <typename T>
bool softmax_runs_by_chunks(const T& alpha);
template <typename R, typename T>
R softmax_by_chunks(const T& alpha);
//// tcrossprod of a plain matrix of vars or of a var_value matrix (functions/tcrossprod.hpp)
template <typename T>
bool tcrossprod_runs_by_chunks(const T& M);
template <typename R, typename T>
R tcrossprod_by_chunks(const T& M);
//// trace of a var_value matrix (functions/trace.hpp)
template <typename T_m>
stan::math::var trace_of_a_var_value_by_chunks(const T_m& m);
//// trace_gen_quad_form(D, A, B) = trace(D B' A B) (functions/trace_gen_quad_form.hpp)
template <typename TD, typename TA, typename TB>
bool trace_gen_quad_form_runs_by_chunks(const TD& D,
                                        const TA& A,
                                        const TB& B);
template <typename TD, typename TA, typename TB>
stan::math::var trace_gen_quad_form_by_chunks(const TD& D,
                                              const TA& A,
                                              const TB& B);

}  // namespace chunked_functions
}  // namespace nico
