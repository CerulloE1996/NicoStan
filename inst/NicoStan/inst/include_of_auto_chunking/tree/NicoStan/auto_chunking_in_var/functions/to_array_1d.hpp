#pragma once
//// to_array_1d, chunk by chunk: Stan's own maths of stan/math/prim/fun/to_array_1d.hpp. Of an Eigen matrix: a Map of
//// the result over the matrix's shape = matrix, element k of the result is element k in column-major order
//// (copy_by_chunks). Of an array of arrays x: y[i size2 + j] = x[i][j], row by row (to_array_1d_of_rows_by_chunks).
//// Both run by functions/rearrangement_run_by_chunks.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (an array of rows: every row a plain std::vector, or a plain row, of numbers or vars, read by chunks, all of one
////  length)
template <typename T>
bool rows_of_an_array_are_read_by_chunks(const T& x) {

      if (x.size() == 0) return false;
      const long length = static_cast<long>(x[0].size());
      for (std::size_t r = 0; r < x.size(); r++) {
            if (static_cast<long>(x[r].size()) != length) return false;
            if (!a_rearrangement_reads_by_chunks(x[r])) return false;
      }
      return true;

}
//// (element k of the result: row k / length's element k % length, when the result is in row order; row k % rows's
////  element k / rows when it is in column-major order of a rows x length matrix)
template <typename T, bool InRowOrder>
struct index_of_an_array_of_rows {

      const T& x;
      long rows;
      long length;
      mutable operand_of_a_rearrangement o;
      mutable long row_read = -1;
      //// (cut D4: the fast index (k % length in row order, k % rows in column-major order) and the slow one (k / length,
      ////  k / rows) stepped with k instead of two integer divisions an element; rearrangement_by_chunks calls this once
      ////  for every k = 0..n-1 in order, rearrangement_run_by_chunks.hpp:298-302)
      mutable long fast = 0;
      mutable long slow = 0;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            (void)k;
            const long r = InRowOrder ? slow : fast;
            j = InRowOrder ? fast : slow;
            if (++fast == (InRowOrder ? length : rows)) {
                  fast = 0;
                  slow++;
            }
            if (r != row_read) {
                  bool read = false;
                  o = operand_of_a_rearrangement_of(x[r], read);
                  row_read = r;
            }
            return o;

      }

};
template <typename R, typename T>
R to_array_1d_of_rows_by_chunks(const T& x) {

      using Row = std::decay_t<decltype(x[0])>;
      const long rows = static_cast<long>(x.size());
      const long length = static_cast<long>(x[0].size());
      const index_of_an_array_of_rows<T, true> index_of{x, rows, length};
      return rearrangement_by_chunks<R>(rows * length, 1, stan::is_var<stan::value_type_t<Row>>::value, index_of);

}

//// (agent 087, 25 Nov) to_array_2d(matrix) of vars, chunk by chunk: Stan's own maths of
//// stan/math/prim/fun/to_array_2d.hpp (result[j][i] = mat_ref.data()[i R + j]: row j of the result is row j of the
//// matrix, its element i the matrix's element j + i R in column-major order). The matrix's R C elements are copied,
//// chunk by chunk, into the two stores of the evaluation by the route above (copy_by_chunks: one node, whose reverse
//// adds each element's adjoint into the matrix's; its handle holds no element and is read only for the two stores);
//// each row of the result is then a handle onto those stores, its C elements read at stride R
//// (hold_an_arena_column_with_adjoints with stride R, operations_piece_02.hpp:244), so no row holds an element of
//// its own. The outer array of R row handles is stock's own return type (std::vector<std::vector<var>>).
template <typename R, typename EigMat>
R to_array_2d_by_chunks(const EigMat& matrix) {

      namespace ac = ::nico::auto_chunking;
      using V = stan::math::var_value<double>;
      const long rows = static_cast<long>(matrix.rows());
      const long cols = static_cast<long>(matrix.cols());
      operand_of_a_rearrangement stores;
      (void)read_an_operation_of_the_engine(
          ac::operation_of_a_held_array(copy_by_chunks<std::vector<V>>(matrix, rows * cols, 1)), stores);
      R result(static_cast<std::size_t>(rows));
      for (long j = 0; j < rows; j++) {
            result[static_cast<std::size_t>(j)] = ac::make_a_held_op_array(
                ac::hold_an_arena_column_with_adjoints(stores.values + j, stores.adjoints + j, cols, rows), cols);
      }
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
