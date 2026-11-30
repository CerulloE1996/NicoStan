#pragma once
//// (what stan/math/prim/prob/wiener_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/wiener_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_alpha, typename T_tau, typename T_beta, typename T_delta>
stan::return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta> wiener_lpdf_by_chunks(const T_y& y,
                                                                                const T_alpha& alpha,
                                                                                const T_tau& tau,
                                                                                const T_beta& beta,
                                                                                const T_delta& delta);

}  // namespace chunked_functions
}  // namespace nico
