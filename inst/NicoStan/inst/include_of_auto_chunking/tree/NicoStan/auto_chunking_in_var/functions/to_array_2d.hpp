#pragma once
//// to_array_2d(matrix), chunk by chunk (agent 087, 25 Nov; moved here from functions/to_array_1d.hpp by #2's ruling 4):
//// Stan's own maths of stan/math/prim/fun/to_array_2d.hpp (result[j][i] = mat_ref.data()[i R + j]: row j of the
//// result is row j of the matrix). The result is a view (#2's ruling 2), the pattern of
//// functions/draws_of_an_rng_in_storage_made_once.hpp:77-103: in one block of the storage made once
//// (numbers_in_storage_made_once: the numbers of the evaluation while one runs, else the chain's blocks made once,
//// else Stan's arena) sit the outer view, the R row views after it, and for numbers the elements row by row; each is
//// placed with placement new and never destroyed, so nothing is freed through it and no array of R rows is made.
//// - vars: the matrix's elements are copied, chunk by chunk, into the two stores of the evaluation by
////   functions/rearrangement_run_by_chunks.hpp (copy_by_chunks: one node, whose reverse adds each element's adjoint
////   into the matrix's); row j is the engine's own held_array, a handle onto those stores, its C elements at stride R
////   (hold_an_arena_column_with_adjoints with stride R, operations_piece_02.hpp:244), so no row holds an element.
//// - numbers (or any element Stan copies): the elements copied row by row, a chunk of rows at a time.
//// Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/to_array_2d_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
#include <stan/math/prim/fun/numbers_held_in_the_storage_made_once.hpp>
#include <new>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (the array type a view of an array is, std::vector<S>: a type, nothing made)
template <typename R>
struct array_of_a_view;
template <typename S>
struct array_of_a_view<::nico::auto_chunking::range_of_an_array<S>> {

      using type = typename ::nico::auto_chunking::range_of_an_array<S>::vector;

};
//// (the numbers one object of type O takes in the storage made once, rounded up)
template <typename O>
constexpr long numbers_of_an_object_in_storage_made_once() {

      return static_cast<long>((sizeof(O) + sizeof(double) - 1) / sizeof(double));

}
//// (one block of the storage made once: the outer view at first, R row views (each the size of a row view of T)
////  from rows on, extra numbers from after on)
struct block_of_a_view_of_rows {

      double* first;
      double* rows;
      double* after;
      long numbers_of_a_row;

};
template <typename T>
inline block_of_a_view_of_rows block_of_a_view_of_rows_in_storage_made_once(const long rows,
                                                                            const long extra_numbers) {

      using row_view_t = ::nico::auto_chunking::range_of_an_array<T>;
      using outer_view_t = ::nico::auto_chunking::range_of_an_array<typename array_of_a_view<row_view_t>::type>;
      constexpr long outer = numbers_of_an_object_in_storage_made_once<outer_view_t>();
      constexpr long one_row = numbers_of_an_object_in_storage_made_once<row_view_t>();
      double* const first = ::nico::auto_chunking::numbers_in_storage_made_once(outer + rows * one_row + extra_numbers);
      return block_of_a_view_of_rows{first, first + outer, first + outer + rows * one_row, one_row};

}
//// (the outer view over the R row views of the block, placed at its first numbers)
template <typename T>
inline const auto& outer_view_of_the_rows(const block_of_a_view_of_rows& block,
                                          const long rows) {

      using row_view_t = ::nico::auto_chunking::range_of_an_array<T>;
      using row_array_t = typename array_of_a_view<row_view_t>::type;
      using outer_view_t = ::nico::auto_chunking::range_of_an_array<row_array_t>;
      const row_array_t* const first_row = reinterpret_cast<const row_view_t*>(block.rows);
      const outer_view_t& outer = *new (block.first) outer_view_t(first_row, static_cast<std::size_t>(rows));
      return static_cast<const typename array_of_a_view<outer_view_t>::type&>(outer);

}

template <typename EigMat>
const std::vector<std::vector<stan::math::var>>& to_array_2d_of_vars_by_chunks(const EigMat& matrix) {

      namespace ac = ::nico::auto_chunking;
      using V = stan::math::var_value<double>;
      using row_view_t = ::nico::auto_chunking::range_of_an_array<V>;
      static_assert(sizeof(ac::held_array) == sizeof(row_view_t), "a held row takes the place of a row view");
      const long rows = static_cast<long>(matrix.rows());
      const long cols = static_cast<long>(matrix.cols());
      operand_of_a_rearrangement stores;
      (void)read_an_operation_of_the_engine(
          ac::operation_of_a_held_array(copy_by_chunks<typename array_of_a_view<row_view_t>::type>(matrix, rows * cols, 1)),
          stores);
      const block_of_a_view_of_rows block = block_of_a_view_of_rows_in_storage_made_once<V>(rows, 0);
      ac::for_each_chunk(rows, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  new (block.rows + j * block.numbers_of_a_row) ac::held_array(
                      ac::hold_an_arena_column_with_adjoints(stores.values + j, stores.adjoints + j, cols, rows), cols);
            }
      });
      return outer_view_of_the_rows<V>(block, rows);

}
template <typename EigMat>
const std::vector<std::vector<stan::value_type_t<EigMat>>>& to_array_2d_in_storage_made_once(const EigMat& matrix) {

      namespace ac = ::nico::auto_chunking;
      using T = stan::value_type_t<EigMat>;
      using row_view_t = ::nico::auto_chunking::range_of_an_array<T>;
      //// (each element copied in place by its own copy, never destroyed: numbers, vars and complex numbers hold no
      ////  memory of their own)
      const long rows = static_cast<long>(matrix.rows());
      const long cols = static_cast<long>(matrix.cols());
      const block_of_a_view_of_rows block = block_of_a_view_of_rows_in_storage_made_once<T>(
          rows, rows * cols * numbers_of_an_object_in_storage_made_once<T>());
      T* const elements = reinterpret_cast<T*>(block.after);
      ac::for_each_chunk(rows, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  for (long i = 0; i < cols; i++) new (elements + j * cols + i) T(matrix.coeff(j, i));
                  new (block.rows + j * block.numbers_of_a_row)
                      row_view_t(elements + j * cols, static_cast<std::size_t>(cols));
            }
      });
      return outer_view_of_the_rows<T>(block, rows);

}
template <typename T>
const std::vector<std::vector<T>>& view_of_an_array_of_rows_in_storage_made_once(
    const std::vector<std::vector<T>>& rows_of_stock) {

      namespace ac = ::nico::auto_chunking;
      using row_view_t = ::nico::auto_chunking::range_of_an_array<T>;
      //// (each element copied in place by its own copy, never destroyed: numbers, vars and complex numbers hold no
      ////  memory of their own)
      const long rows = static_cast<long>(rows_of_stock.size());
      const long cols = rows > 0 ? static_cast<long>(rows_of_stock[0].size()) : 0;
      const block_of_a_view_of_rows block = block_of_a_view_of_rows_in_storage_made_once<T>(
          rows, rows * cols * numbers_of_an_object_in_storage_made_once<T>());
      T* const elements = reinterpret_cast<T*>(block.after);
      ac::for_each_chunk(rows, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  for (long i = 0; i < cols; i++) {
                        new (elements + j * cols + i)
                            T(rows_of_stock[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]);
                  }
                  new (block.rows + j * block.numbers_of_a_row)
                      row_view_t(elements + j * cols, static_cast<std::size_t>(cols));
            }
      });
      return outer_view_of_the_rows<T>(block, rows);

}

}  // namespace chunked_functions
}  // namespace nico
