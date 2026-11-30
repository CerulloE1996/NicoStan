#pragma once
//// (what stan/math/prim/prob/binomial_lpmf.hpp reads to run itself chunk by chunk; defined in functions/binomial_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_N, typename T_prob>
stan::return_type_t<T_prob> binomial_lpmf_by_chunks(const T_n& n,
                                                    const T_N& N,
                                                    const T_prob& theta);

}  // namespace chunked_functions
}  // namespace nico
