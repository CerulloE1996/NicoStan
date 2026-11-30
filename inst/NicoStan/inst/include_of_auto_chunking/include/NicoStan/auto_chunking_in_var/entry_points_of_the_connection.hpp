#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// The entry points of auto-chunking's connection, declared before any Stan header: the hooks inside Stan Math's
//// own headers call them, and connection.hpp defines them after Stan's core and the reducer's copy.
//// -------------------------------------------------------------------------------------------------------------

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

#include <type_traits>
#include <vector>

////
//// ---- The entry points the hooks call (defined below, after Stan's core and the reducer's copy) --------------
////
namespace nico {
namespace chunked_var {

//// true when the call has R rows, R is cut, and it is not inside a piece
template <typename... Args>
inline bool nico_takes_over(const Args&... args);
//// a function that works row by row, held: a column vector of the call's rows, none of its vars made
template <typename F, typename... Args>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> nico_defer_rowwise(const F& f,
                                                                                           const Args&... args);
//// a function that sums rows, closed through the copy of nico_reduce_sum_static
template <typename F, typename... Args>
inline stan::math::var_value<double> nico_close_rowwise(const F& f,
                                                        const Args&... args);
//// a parameter vector of R rows read by the deserializer, held as its first var
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> nico_hold_read(
    const stan::math::var_value<double>* first,
    Eigen::Index R);
//// row i (from 0) of a column vector of var of R rows, closed as the sum of that one row
template <typename T>
inline stan::math::var_value<double> nico_row_of(const T& x,
                                                 Eigen::Index i);
//// Stan's indexing of a column vector, row vector or matrix of var (its own type, not an expression): a held one
//// is read through the connection, any other as Stan reads it
template <typename T>
inline constexpr bool is_plain_var_vector_v
    = std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
      || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
template <typename T>
inline constexpr bool is_plain_var_matrix_v
    = std::is_same<std::decay_t<T>,
                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value;
//// true when the container is held (none of its vars exists)
template <typename T>
inline bool nico_is_held(const T& x);
//// its values [first, first + n) (a segment, head or tail): a view when n is cut, else those values made
template <typename V>
inline V nico_segment_of(const V& v,
                         Eigen::Index first,
                         Eigen::Index n);
//// all its values in column-major order, as a column vector or a row vector (Stan's to_vector, to_row_vector)
template <typename Plain,
          typename T>
inline Plain nico_values_as(const T& x);
//// its values at Stan's multi-index (from 1, already checked): a view when their number is cut, else made
template <typename V>
inline V nico_gathered_of(const V& v,
                          const std::vector<int>& ns);
//// row i (from 0) of a matrix: a view when its columns are cut, else its values made
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> nico_matrix_row_of(const M& x,
                                                                                           Eigen::Index i);
//// column j (from 0) of a matrix: a view when its rows are cut, else its values made
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> nico_matrix_column_of(const M& x,
                                                                                              Eigen::Index j);
//// the rows at Stan's multi-index (from 1, already checked) of column j (from 0) of a matrix
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> nico_matrix_column_at(
    const M& x,
    const std::vector<int>& ns,
    Eigen::Index j);
//// the rows at Stan's multi-index (from 1, already checked) of a matrix, every column
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> nico_matrix_rows_at(
    const M& x,
    const std::vector<int>& ns);
//// rows [r, r + rows) (from 0) of columns [c, c + cols) of a matrix, or of its columns at Stan's multi-index
//// columns (from 1, already checked) when it is not nullptr: a view when its rows are cut, else its values made
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> nico_matrix_block_of(
    const M& x,
    Eigen::Index r,
    Eigen::Index rows,
    Eigen::Index c,
    Eigen::Index cols,
    const std::vector<int>* columns);
//// a matrix's values at Stan's multi-indices of rows (or the one row, from 0, when row_ns is nullptr) and of
//// columns (from 1, already checked), as Plain (a matrix, or the row vector of one row)
template <typename Plain,
          typename M>
inline Plain nico_matrix_values_at(const M& x,
                                   const std::vector<int>* row_ns,
                                   Eigen::Index row,
                                   const std::vector<int>& col_ns);
//// the diagonal of a matrix (Stan's diagonal): a view when its number of values is cut, else its values made
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> nico_matrix_diagonal_of(const M& x);
//// Stan's x[idx] = y for a column vector x, or m[idx, j] = y for column c of a matrix (idx from 1, already
//// checked): written by index as a held column when x or y is held, else as Stan writes it
template <typename M,
          typename Y>
inline void nico_scatter_into_the_column(M& x,
                                         Eigen::Index c,
                                         const std::vector<int>& ns,
                                         const Y& y);
//// Stan's x[i] = y, m[i, j] = y, m[i, idx] = y and m[i] = y (from 0, already checked): element (rows[k],
//// cols[k]) written from value k of y (a scalar: every k), by runs when the container is held, else as Stan
//// writes
template <typename M,
          typename Y>
inline void nico_write_into_the_elements(M& x,
                                         const std::vector<Eigen::Index>& rows,
                                         const std::vector<Eigen::Index>& cols,
                                         const Y& y);
//// two column vectors one after the other (append_row), held when either is held or their rows are cut
template <typename TA,
          typename TB>
inline bool nico_takes_over_stacking(const TA& A,
                                     const TB& B);
template <typename TA,
          typename TB>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> nico_defer_stacked(const TA& A,
                                                                                           const TB& B);
//// two matrices (or row vectors) one above the other (append_row), held by columns
template <typename TA,
          typename TB>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> nico_stacked_matrix_of(
    const TA& A,
    const TB& B);
//// true when A * B has B's columns to cut (or B held or cut) and A whole; A * B then by its values, by columns
template <typename TA,
          typename TB>
inline bool nico_takes_over_product_by_columns(const TA& A,
                                               const TB& B);
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_defer_product_by_columns_as(const TA& A,
                                              const TB& B);
//// A * B cut inside (A's columns, B's rows), fewer values than a chunk: each value closed, a sum of N terms
template <typename TA,
          typename TB>
inline bool nico_takes_over_product_by_its_inner_values(const TA& A,
                                                        const TB& B);
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_product_by_its_inner_values_as(const TA& A,
                                                 const TB& B);
//// a column vector or row vector of var, or the transpose of one (Stan's transpose of a vector)
template <typename T>
struct is_var_vector_or_its_transpose : std::integral_constant<bool, is_plain_var_vector_v<T>> {};
template <typename V>
struct is_var_vector_or_its_transpose<Eigen::Transpose<V>>
    : std::integral_constant<bool, is_plain_var_vector_v<V>> {};
template <typename T>
inline constexpr bool is_var_vector_or_its_transpose_v = is_var_vector_or_its_transpose<std::decay_t<T>>::value;
//// Stan's rep_matrix of a vector or row vector of var (or its transpose): held by its values when they are cut
template <typename V>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> nico_repeated_matrix_of(
    const V& x,
    int n);
//// a nico_ function of NicoSIMD on all the values of x, with its own kernel of one chunk K
template <typename K, typename X>
inline Eigen::Matrix<stan::math::var_value<double>, std::decay_t<X>::RowsAtCompileTime,
                     std::decay_t<X>::ColsAtCompileTime> nico_kernel_of(const X& x);
//// a function that works value by value, held as the call's own container (a column vector, a row vector, or a
//// rows x cols matrix)
template <typename Plain, typename F, typename... Args>
inline Plain nico_defer_rowwise_as(Eigen::Index rows,
                                   Eigen::Index cols,
                                   const F& f,
                                   const Args&... args);
//// true when A * B has A's rows to cut and B is whole
template <typename TA,
          typename TB>
inline bool nico_takes_over_product(const TA& A,
                                    const TB& B);
//// A * B held, each piece its rows of A times B
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_defer_product_as(TA&& A,
                                   const TB& B);
//// true when A * B grows with N where no other route of a product takes it; A * B then by its values, in tiles
template <typename TA,
          typename TB>
inline bool nico_takes_over_product_by_tiles(const TA& A,
                                             const TB& B);
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_defer_product_by_tiles_as(const TA& A,
                                            const TB& B);
//// Stan's cumulative_sum of a column or row vector of var of R rows (R cut), held: each piece its carry (the sum
//// of the rows before it) plus Stan's own cumulative sum of its rows
template <typename V>
inline V nico_defer_cumulative_sum(const V& x);
//// an operand that does not grow with N, given to every piece whole whatever its length (a density's
//// cut-points): never cut, and not one of the call's rows
template <typename X>
struct as_whole {

      using type = X;
      const X& x;

};
template <typename T>
struct is_whole_operand : std::false_type {};
template <typename X>
struct is_whole_operand<as_whole<X>> : std::true_type {};
//// a matrix operand cut by its rows, each row one of the call's rows (a GLM's x): its pieces are its blocks of
//// rows
template <typename X>
struct as_rows {

      using type = X;
      const X& x;

};
template <typename T>
struct is_rows_operand : std::false_type {};
template <typename X>
struct is_rows_operand<as_rows<X>> : std::true_type {};

}  // namespace chunked_var
}  // namespace nico
