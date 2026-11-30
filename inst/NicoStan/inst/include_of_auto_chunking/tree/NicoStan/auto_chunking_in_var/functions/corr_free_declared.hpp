#pragma once
//// (what stan/math/rev/constraint/corr_free.hpp reads to run corr_free chunk by chunk; defined in
////  functions/corr_free.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y: a plain column of vars of more than min(50, chunk_size) rows, cut, read by chunks, each in [-1, 1]; the result
////  atanh(y) holds no rows of its own: a handle onto the engine's operation over the two stores of the evaluation,
////  its values and its adjoints)
template <typename T>
stan::plain_type_t<T> corr_free_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
