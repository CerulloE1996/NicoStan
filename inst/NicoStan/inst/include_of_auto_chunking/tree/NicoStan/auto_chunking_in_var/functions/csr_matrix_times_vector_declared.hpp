#pragma once
//// (what stan/math/rev/fun/csr_matrix_times_vector.hpp reads to run itself chunk by chunk; defined in
////  functions/csr_matrix_times_vector.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (w and b each a column of numbers or of vars, at least one of vars; more than min(50, chunk_size) elements in all;
////  the result is the caller's column of vars, filled in by reference with the engine's held column over two stores
////  of the evaluation, no rows of its own)
template <typename Result, typename T1, typename T2>
void csr_matrix_times_vector_by_chunks(Result& result,
                                       const int m,
                                       const int n,
                                       const T1& w,
                                       const std::vector<int>& v,
                                       const std::vector<int>& u,
                                       const T2& b);

}  // namespace chunked_functions
}  // namespace nico
