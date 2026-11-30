#pragma once
//// (what stan/math/prim/constraint/identity_constrain.hpp reads to run identity_constrain chunk by chunk; defined in
////  functions/identity_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y: a plain column of vars of more than min(50, chunk_size) rows, read by chunks; the result holds no rows of its
////  own: a handle onto the engine's operation over the two stores of the evaluation, its values and its adjoints)
template <typename T>
stan::plain_type_t<T> identity_constrain_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
