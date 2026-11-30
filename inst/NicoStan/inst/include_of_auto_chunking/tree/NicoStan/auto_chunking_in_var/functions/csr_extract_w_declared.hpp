#pragma once
//// (what stan/math/prim/fun/csr_extract_w.hpp reads to run itself chunk by chunk; defined in
////  functions/csr_extract_w.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (A a row-major sparse matrix of vars with more than min(50, chunk_size) non-zeros; the result is the caller's
////  column of vars, filled in by reference with the engine's held column over two stores of the evaluation)
template <typename Result, typename SparseOfVars>
void csr_extract_w_by_chunks(Result& result,
                             const SparseOfVars& A);

}  // namespace chunked_functions
}  // namespace nico
