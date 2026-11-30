#pragma once
//// (what stan/math/prim/prob/matrix_normal_prec_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/matrix_normal_prec_lpdf.hpp, agent 103)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_Mu, typename T_Sigma, typename T_D>
stan::return_type_t<T_y, T_Mu, T_Sigma, T_D> matrix_normal_prec_lpdf_by_chunks(const T_y& y,
                                                                               const T_Mu& Mu,
                                                                               const T_Sigma& Sigma,
                                                                               const T_D& D);

}  // namespace chunked_functions
}  // namespace nico
