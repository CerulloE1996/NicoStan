#pragma once
//// (what stan/math/rev/fun/cumulative_sum.hpp reads to run itself chunk by chunk; defined in
////  functions/cumulative_sum.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (x a plain column of vars of more than min(50, chunk_size) rows, cut, read by chunks: elementwise_runs_by_chunks)
template <typename T>
stan::plain_type_t<T> cumulative_sum_by_chunks(const T& x);
//// (x a var_value of a column or row vector of more than min(50, chunk_size) elements: runs_by_chunks)
template <typename T>
T cumulative_sum_of_a_var_value_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
