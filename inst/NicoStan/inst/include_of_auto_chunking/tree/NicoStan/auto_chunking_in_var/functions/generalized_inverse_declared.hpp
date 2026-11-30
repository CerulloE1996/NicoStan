#pragma once
//// (what stan/math/rev/fun/generalized_inverse.hpp reads to run itself by chunks of columns; defined in
////  functions/generalized_inverse_by_columns.hpp, included after the engine)
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/meta/promote_var_matrix.hpp>

namespace nico {
namespace chunked_functions {

//// (a non-square var_value matrix or plain matrix of vars of more than min(50, chunk_size) elements, read by chunks)
template <typename T>
inline bool generalized_inverse_runs_by_chunks(const T& G);
//// (Stan's own generalized_inverse of rev/fun/generalized_inverse.hpp for rows != cols, its LDLT solve in the store and
////  its reverse a chunk of columns at a time)
template <typename T>
inline stan::promote_var_matrix_t<T, T> generalized_inverse_by_chunks(const T& G);

}  // namespace chunked_functions
}  // namespace nico
