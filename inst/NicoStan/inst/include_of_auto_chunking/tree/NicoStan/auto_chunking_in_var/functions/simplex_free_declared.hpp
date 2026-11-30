#pragma once
//// (what stan/math/prim/constraint/simplex_free.hpp reads to run simplex_free chunk by chunk; defined in
////  functions/simplex_free.hpp; agent 013, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (x: a simplex of K rows, a plain column of vars of more than min(50, chunk_size) rows, read by chunks; the K - 1
////  free values returned hold no rows of their own: a handle onto the engine's operation over the two stores of the
////  evaluation, their values and their adjoints)
template <typename T>
stan::plain_type_t<T> simplex_free_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
