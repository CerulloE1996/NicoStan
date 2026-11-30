#pragma once
//// (what stan/math/prim/constraint/positive_ordered_free.hpp reads to run positive_ordered_free chunk by chunk;
////  defined in functions/positive_ordered_free.hpp; agent 013, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: a plain column of vars, positive and ordered, of more than min(50, chunk_size) rows, read by chunks; the free
////  vector returned holds no rows of its own: a handle onto the engine's operation over the two stores of the
////  evaluation, its values and its adjoints)
template <typename T>
stan::plain_type_t<T> positive_ordered_free_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
