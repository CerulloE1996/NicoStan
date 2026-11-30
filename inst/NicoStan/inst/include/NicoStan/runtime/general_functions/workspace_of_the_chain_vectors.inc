#ifndef STAN_MATH_REV_CORE_VECTORS_OF_THE_CHAIN_WORKSPACE_HPP
#define STAN_MATH_REV_CORE_VECTORS_OF_THE_CHAIN_WORKSPACE_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core/chainablestack.hpp>

namespace nico {
namespace made_once_per_chain {

//// -------------------------------------------------------------------------------------
//// The kinds of object of NicoStan's gradient calls, each made once in the chain's workspace: the parameters as the
//// chain's own vector, the nuisance block of the call, and the record of a chunk-local leapfrog step
struct the_parameters_of_the_gradient_of_the_chain {};
struct the_nuisance_block_of_the_gradient_call_of_the_chain {};
struct the_chunk_local_leapfrog_step_of_the_chain {};

//// -------------------------------------------------------------------------------------
//// The chain's vector of kind (T, Tag): made once in the chain's workspace, sized at the chain's first call, and the
//// same vector at every later call (sized again only when the size asked for changes)
template <typename T,
          typename Tag>
inline Eigen::Matrix<T, -1, 1>& vector_of_the_chain(const Eigen::Index size) {

      Eigen::Matrix<T, -1, 1>& vector = object_made_once<Eigen::Matrix<T, -1, 1>, Tag>();
      if (__builtin_expect(vector.size() != size, 0)) {
            vector.resize(size);
      }
      return vector;

}

}  // namespace made_once_per_chain
}  // namespace nico

#endif
