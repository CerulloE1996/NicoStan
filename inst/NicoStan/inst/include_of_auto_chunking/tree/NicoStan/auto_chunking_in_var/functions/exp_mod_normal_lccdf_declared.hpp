#pragma once
//// (what stan/math/prim/prob/exp_mod_normal_lccdf.hpp reads to run itself chunk by chunk; defined in
////  functions/exp_mod_normal_lccdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lccdf_by_chunks(const T_y& y,
                                                                                     const T_loc& mu,
                                                                                     const T_scale& sigma,
                                                                                     const T_inv_scale& lambda);

}  // namespace chunked_functions
}  // namespace nico
