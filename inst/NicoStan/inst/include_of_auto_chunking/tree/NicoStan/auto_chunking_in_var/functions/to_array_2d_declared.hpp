#pragma once
//// (what stan/math/prim/fun/to_array_2d.hpp reads to run itself chunk by chunk; defined in functions/to_array_2d.hpp
////  (agent 087, 25 Nov, moved there from functions/to_array_1d.hpp by #2's ruling 4). Every result is a view, a
////  const std::vector<std::vector<T>>& over row views placed in the storage made once, never destroyed (#2's ruling 2,
////  the pattern of functions/draws_of_an_rng_in_storage_made_once.hpp:77-103), so no array of R rows is made)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (a plain matrix, column or row of vars read by chunks: each row a handle onto the two stores of the evaluation)
template <typename EigMat>
const std::vector<std::vector<stan::math::var>>& to_array_2d_of_vars_by_chunks(const EigMat& matrix);
//// (a matrix of numbers, or of any element Stan copies: the elements row by row in the storage made once)
template <typename EigMat>
const std::vector<std::vector<stan::value_type_t<EigMat>>>& to_array_2d_in_storage_made_once(const EigMat& matrix);
//// (stock's own result, at most min(50, chunk_size) elements or outside an evaluation, given as the same view)
template <typename T>
const std::vector<std::vector<T>>& view_of_an_array_of_rows_in_storage_made_once(
    const std::vector<std::vector<T>>& rows);

}  // namespace chunked_functions
}  // namespace nico
