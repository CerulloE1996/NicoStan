#pragma once
//// (what stan/math/prim/fun/csr_to_dense_matrix.hpp reads to run itself chunk by chunk; defined in
////  functions/csr_to_dense_matrix.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (w a column of vars, the m x n result of more than min(50, chunk_size) elements; the result is the caller's matrix
////  of vars, filled in by reference with the engine's held columns (or rows) over two stores of the evaluation;
////  false when the engine cuts neither its rows nor its columns, and the result is then left as it was)
template <typename Result, typename T>
bool csr_to_dense_matrix_by_chunks(Result& result,
                                   const int m,
                                   const int n,
                                   const T& w,
                                   const std::vector<int>& v,
                                   const std::vector<int>& u);

}  // namespace chunked_functions
}  // namespace nico
