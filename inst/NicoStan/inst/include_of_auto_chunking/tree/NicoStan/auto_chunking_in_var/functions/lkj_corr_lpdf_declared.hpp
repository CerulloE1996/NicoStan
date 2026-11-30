#pragma once
//// (what stan/math/prim/prob/lkj_corr_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/lkj_corr_lpdf.hpp, agent 103)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (declared only: defined in functions/multi_normal_cholesky_lpdf.hpp; agent 103's six wirings gate on it)
template <typename T>
inline bool a_matrix_is_a_plain_buffer(const T& m);

template <bool propto, typename T_y, typename T_shape>
stan::return_type_t<T_y, T_shape> lkj_corr_lpdf_by_chunks(const T_y& y,
                                                          const T_shape& eta);

}  // namespace chunked_functions
}  // namespace nico
