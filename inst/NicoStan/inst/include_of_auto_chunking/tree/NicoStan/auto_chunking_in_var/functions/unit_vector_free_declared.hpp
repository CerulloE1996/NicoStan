#pragma once
//// (what stan/math/prim/constraint/unit_vector_free.hpp reads to run unit_vector_free chunk by chunk; defined in
////  functions/unit_vector_free.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (x: a plain column of vars of more than min(50, chunk_size) rows, cut, read by chunks; the result holds no rows of
////  its own: a handle onto the engine's operation over the two stores of the evaluation, its values and its adjoints)
template <typename T>
stan::plain_type_t<T> unit_vector_free_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
