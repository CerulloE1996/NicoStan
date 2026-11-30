#pragma once
//// (what stan/math/prim/fun/pseudo_eigenvectors.hpp reads to run itself over the store of the evaluation, a matrix of
////  vars of more than min(50, chunk_size) elements; defined in functions/pseudo_eigenvectors.hpp, included after the
////  engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/prim/meta.hpp>

namespace nico {
namespace chunked_functions {

template <typename T>
inline bool square_matrix_runs_by_chunks(const T& m);
template <typename EigMat>
inline stan::return_var_matrix_t<EigMat> pseudo_eigenvectors_by_steps(const EigMat& m);

}  // namespace chunked_functions
}  // namespace nico
