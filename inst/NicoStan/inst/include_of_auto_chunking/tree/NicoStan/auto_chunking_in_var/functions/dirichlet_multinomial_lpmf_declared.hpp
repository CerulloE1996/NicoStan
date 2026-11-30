#pragma once
//// (what stan/math/prim/prob/dirichlet_multinomial_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/dirichlet_multinomial_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prior_size>
stan::return_type_t<T_prior_size> dirichlet_multinomial_lpmf_by_chunks(const std::vector<int>& ns,
                                                                       const T_prior_size& alpha);

}  // namespace chunked_functions
}  // namespace nico
