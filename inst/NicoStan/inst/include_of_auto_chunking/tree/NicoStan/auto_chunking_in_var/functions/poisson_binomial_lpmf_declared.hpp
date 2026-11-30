#pragma once
//// (what stan/math/prim/prob/poisson_binomial_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/poisson_binomial_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lpmf_by_chunks(const T_y& y,
                                                             const T_theta& theta);

}  // namespace chunked_functions
}  // namespace nico
