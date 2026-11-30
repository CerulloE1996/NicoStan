#pragma once
//// (what stan/math/rev/fun/cholesky_decompose.hpp reads to run itself by chunks of columns; defined in
////  functions/square_matrix_of_vars_run_by_columns.hpp and functions/cholesky_decompose_by_columns.hpp, included after
////  the engine through functions/included_by_W_ROUTES.hpp)
#include <stan/math/rev/meta.hpp>

namespace nico {
namespace chunked_functions {

//// (a square var_value matrix or plain matrix of vars of more than min(50, chunk_size) elements, read by chunks)
template <typename T>
inline bool square_matrix_runs_by_chunks(const T& m);
//// (Stan's own cholesky_decompose of rev/fun/cholesky_decompose.hpp, its factor in the store and its reverse a chunk
////  of columns at a time)
template <typename T>
inline stan::return_var_matrix_t<T> cholesky_decompose_by_chunks(const T& A);

}  // namespace chunked_functions
}  // namespace nico
