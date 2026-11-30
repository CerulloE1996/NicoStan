#pragma once
//// (what stan/math/rev/constraint/sum_to_zero_constrain.hpp and stan/io/deserializer.hpp read to run
////  sum_to_zero_constrain chunk by chunk; defined in functions/sum_to_zero_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the K - 1 free values, a column of vars; a linear transform, no Jacobian; the zero-sum z of K rows returned holds
////  no rows of its own: a handle onto the engine's operation over the two stores of the evaluation, its values and its
////  adjoints)
template <typename T>
stan::plain_type_t<T> sum_to_zero_constrain_by_chunks(const T& y);
//// (sum_to_zero_constrain runs chunk by chunk when its K rows are bigger than min(50, chunk_size) and cut, and y is read
////  by chunks)
template <typename T>
bool sum_to_zero_runs_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
