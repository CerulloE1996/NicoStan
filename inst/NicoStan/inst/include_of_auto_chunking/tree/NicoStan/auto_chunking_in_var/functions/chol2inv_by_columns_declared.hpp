#pragma once
//// (what stan/math/prim/fun/chol2inv.hpp reads to run itself by chunks of columns for a matrix of vars; defined in
////  functions/square_matrix_of_vars_run_by_columns.hpp and functions/chol2inv_by_columns.hpp, included after the engine
////  through functions/included_by_W_ROUTES.hpp)
#include <stan/math/prim/meta.hpp>

namespace nico {
namespace chunked_functions {

//// (a square var_value matrix or plain matrix of vars of more than min(50, chunk_size) elements, read by chunks)
template <typename T>
inline bool square_matrix_runs_by_chunks(const T& m);
//// (Stan's own chol2inv of prim/fun/chol2inv.hpp for a plain matrix of vars, its solve and its reverse a chunk of
////  columns at a time)
template <typename T>
inline stan::plain_type_t<T> chol2inv_by_chunks(const T& L);

}  // namespace chunked_functions
}  // namespace nico
