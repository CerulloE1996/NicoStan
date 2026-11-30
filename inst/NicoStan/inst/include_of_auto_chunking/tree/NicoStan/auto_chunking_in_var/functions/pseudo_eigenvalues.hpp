#pragma once
//// pseudo_eigenvalues of a K x K matrix of vars run by steps (functions/pseudo_eigen_run_by_steps.hpp): Stan's own body of
//// stan/math/prim/fun/pseudo_eigenvalues.hpp (Eigen::EigenSolver, then pseudoEigenvalueMatrix()), its steps on numbers
//// over the store, one node, its reverse Stan's own autodiff of those steps in nested passes a chunk at a time
#include <NicoStan/auto_chunking_in_var/functions/pseudo_eigen_run_by_steps.hpp>

namespace nico {
namespace chunked_functions {

template <typename EigMat>
inline stan::return_var_matrix_t<EigMat> pseudo_eigenvalues_by_steps(const EigMat& m) {

      using result_t = stan::return_var_matrix_t<EigMat>;
      const pseudo_eigen_steps::pseudo_eigen_run_by_steps s = pseudo_eigen_steps::pseudo_eigen_forward(m, false);
      if (!s.trivial) (void)(new pseudo_eigen_steps::node_of_a_pseudo_eigen_run_by_steps(s));
      return result_over_two_stores<result_t>(s.result, s.result_adj, s.K, s.K);

}

}  // namespace chunked_functions
}  // namespace nico
