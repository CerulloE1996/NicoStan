#pragma once
//// (what stan/math/prim/prob/lkj_corr_cholesky_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/lkj_corr_cholesky_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_covar, typename T_shape>
stan::return_type_t<T_covar, T_shape> lkj_corr_cholesky_lpdf_by_chunks(const T_covar& L,
                                                                       const T_shape& eta);

}  // namespace chunked_functions
}  // namespace nico
