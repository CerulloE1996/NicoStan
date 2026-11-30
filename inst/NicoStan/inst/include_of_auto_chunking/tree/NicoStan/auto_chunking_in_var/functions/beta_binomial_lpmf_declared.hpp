#pragma once
//// (what stan/math/prim/prob/beta_binomial_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/beta_binomial_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_N, typename T_size1, typename T_size2>
stan::return_type_t<T_size1, T_size2> beta_binomial_lpmf_by_chunks(const T_n& n,
                                                                   const T_N& N,
                                                                   const T_size1& alpha,
                                                                   const T_size2& beta);

}  // namespace chunked_functions
}  // namespace nico
