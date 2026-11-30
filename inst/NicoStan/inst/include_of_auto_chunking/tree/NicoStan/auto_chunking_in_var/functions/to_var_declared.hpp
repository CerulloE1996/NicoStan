#pragma once
//// (what stan/math/rev/fun/to_var.hpp reads to run itself chunk by chunk; defined in functions/to_var.hpp, agent 088,
////  25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

//// (Result: Stan's own result type of that to_var, a column, row vector or matrix of vars or a std::vector of vars; x the
////  numbers, of more than min(50, chunk_size) elements whilst an evaluation runs outside a chunk)
template <typename Result, typename T>
Result to_var_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
