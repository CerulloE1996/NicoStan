#pragma once
//// (what stan/math/prim/prob/wiener_full_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/wiener_full_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_a, typename T_t0, typename T_w, typename T_v, typename T_sv,
          typename T_sw, typename T_st0>
stan::return_type_t<T_y, T_a, T_t0, T_w, T_v, T_sv, T_sw, T_st0> wiener_full_lpdf_by_chunks(
    const T_y& y, const T_a& a, const T_t0& t0, const T_w& w, const T_v& v, const T_sv& sv, const T_sw& sw,
    const T_st0& st0, const double& precision_derivatives);

}  // namespace chunked_functions
}  // namespace nico
