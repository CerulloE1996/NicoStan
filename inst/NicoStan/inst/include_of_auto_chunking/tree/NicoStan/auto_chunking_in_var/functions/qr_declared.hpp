#pragma once
//// (what stan/math/prim/fun/qr.hpp, qr_Q.hpp, qr_R.hpp, qr_thin.hpp and qr_thin_Q.hpp read to run themselves over the
////  store of the evaluation, a matrix of vars of more than min(50, chunk_size) elements; all five defined at the end of
////  functions/householder_qr_in_the_store.hpp, included after the engine. One declared file for the five: the reuse
////  hook refused a new qr_Q_declared.hpp, qr_R_declared.hpp, qr_thin_declared.hpp and qr_thin_Q_declared.hpp until
////  .stan files were opened, which the recipe bans)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename Result, typename EigMat>
Result qr_by_chunks(const EigMat& m);
template <typename Result, typename EigMat>
Result qr_Q_by_chunks(const EigMat& m);
template <typename Result, typename EigMat>
Result qr_R_by_chunks(const EigMat& m);
template <typename Result, typename EigMat>
Result qr_thin_by_chunks(const EigMat& m);
template <typename Result, typename EigMat>
Result qr_thin_Q_by_chunks(const EigMat& m);
//// (prim/fun/qr_thin_R.hpp; added 25 Nov 22:0x by agent 092, the same file)
template <typename Result, typename EigMat>
Result qr_thin_R_by_chunks(const EigMat& m);

}  // namespace chunked_functions
}  // namespace nico
