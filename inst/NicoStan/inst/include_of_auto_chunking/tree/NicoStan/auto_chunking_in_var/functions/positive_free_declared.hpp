#pragma once
//// (what stan/math/prim/constraint/positive_free.hpp reads to run positive_free chunk by chunk; defined in
////  functions/positive_free.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y: a plain column of vars of more than min(50, chunk_size) rows, read by chunks; the result log(y) holds no rows
////  of its own: a handle onto the engine's operation over the two stores of the evaluation)
template <typename T>
stan::plain_type_t<T> positive_free_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
