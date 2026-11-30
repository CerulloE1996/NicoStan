#pragma once
//// (what stan/math/rev/constraint/cholesky_factor_free.hpp reads to run cholesky_factor_free chunk by chunk; defined
////  in functions/cholesky_factor_free.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: an M x N Cholesky factor (M >= N), a plain column-major matrix of vars of more than min(50, chunk_size)
////  elements; the result, its (N (N + 1)) / 2 + (M - N) N free values, holds no rows of its own: a handle onto the
////  engine's operation over the two stores of the evaluation, its values and its adjoints)
template <typename T>
auto cholesky_factor_free_by_chunks(const T& y);
//// (cholesky_factor_free runs chunk by chunk when y is a matrix the engine reads by chunks and its M N elements are
////  bigger than min(50, chunk_size), during an evaluation, outside a chunk)
template <typename T>
bool cholesky_factor_free_runs_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
