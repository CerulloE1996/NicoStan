#pragma once
//// (what stan/math/prim/prob/lkj_cov_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/lkj_cov_lpdf.hpp, agent 103)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> lkj_cov_lpdf_by_chunks(const T_y& y,
                                                                         const T_loc& mu,
                                                                         const T_scale& sigma,
                                                                         const T_shape& eta);

}  // namespace chunked_functions
}  // namespace nico
