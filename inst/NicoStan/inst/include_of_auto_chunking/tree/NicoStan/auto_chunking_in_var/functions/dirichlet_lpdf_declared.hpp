#pragma once
//// (what stan/math/prim/prob/dirichlet_lpdf.hpp reads to run itself chunk by chunk; defined in functions/dirichlet_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prob, typename T_prior_size>
stan::return_type_t<T_prob, T_prior_size> dirichlet_lpdf_by_chunks(const T_prob& theta,
                                                                   const T_prior_size& alpha);

}  // namespace chunked_functions
}  // namespace nico
