#pragma once
//// (what stan/math/rev/fun/singular_values.hpp and stan/math/rev/fun/svd.hpp read to run themselves over the store of
////  the evaluation, a matrix of vars (a var_value or a plain matrix of vars) of more than min(50, chunk_size) elements;
////  both defined in functions/jacobi_svd_in_the_store.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename Result, typename EigMat>
Result singular_values_by_chunks(const EigMat& m);
template <typename Result, typename EigMat>
Result svd_by_chunks(const EigMat& m);
//// (rev/fun/svd_U.hpp, rev/fun/svd_V.hpp; added 25 Nov 22:0x by agent 092, the same file)
template <typename Result, typename EigMat>
Result svd_U_by_chunks(const EigMat& m);
template <typename Result, typename EigMat>
Result svd_V_by_chunks(const EigMat& m);

}  // namespace chunked_functions
}  // namespace nico
