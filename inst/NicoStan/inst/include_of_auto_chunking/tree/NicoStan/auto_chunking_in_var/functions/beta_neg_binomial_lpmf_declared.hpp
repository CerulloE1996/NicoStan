#pragma once
//// (what stan/math/prim/prob/beta_neg_binomial_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/beta_neg_binomial_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_r, typename T_alpha, typename T_beta>
stan::return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_lpmf_by_chunks(const T_n& n,
                                                                           const T_r& r,
                                                                           const T_alpha& alpha,
                                                                           const T_beta& beta);

}  // namespace chunked_functions
}  // namespace nico
