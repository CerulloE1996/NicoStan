#pragma once
//// (what stan/math/prim/prob/multinomial_logit_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/multinomial_logit_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_beta>
stan::return_type_t<T_beta> multinomial_logit_lpmf_by_chunks(const std::vector<int>& ns,
                                                             const T_beta& beta);

}  // namespace chunked_functions
}  // namespace nico
