#pragma once
//// exp_mod_normal_lpdf_by_chunks, declared for stan/math/prim/prob/exp_mod_normal_lpdf.hpp (included after Stan's own
//// includes); defined in functions/exp_mod_normal_lpdf.hpp, included after the engine (operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lpdf_by_chunks(const T_y& y,
                                                                                    const T_loc& mu,
                                                                                    const T_scale& sigma,
                                                                                    const T_inv_scale& lambda);

}  // namespace chunked_functions
}  // namespace nico
