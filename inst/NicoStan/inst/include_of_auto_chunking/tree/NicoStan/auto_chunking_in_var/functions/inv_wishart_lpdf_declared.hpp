#pragma once
//// (what stan/math/prim/prob/inv_wishart_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/inv_wishart_lpdf.hpp, agent 103)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> inv_wishart_lpdf_by_chunks(const T_y& W,
                                                                    const T_dof& nu,
                                                                    const T_scale& S);

}  // namespace chunked_functions
}  // namespace nico
