#pragma once
//// (what stan/math/prim/constraint/offset_multiplier_free.hpp reads to run offset_multiplier_free chunk by chunk;
////  defined in functions/offset_multiplier_free.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y: a plain column of vars of more than min(50, chunk_size) rows, read by chunks; offset and multiplier: numbers,
////  checked by stock before the call; the result (y - offset) / multiplier holds no rows of its own)
template <typename T>
stan::plain_type_t<T> offset_multiplier_free_by_chunks(const double offset,
                                                       const double multiplier,
                                                       const T& y);

}  // namespace chunked_functions
}  // namespace nico
