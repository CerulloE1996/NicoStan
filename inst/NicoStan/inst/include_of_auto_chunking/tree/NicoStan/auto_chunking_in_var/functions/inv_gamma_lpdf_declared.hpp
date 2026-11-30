#pragma once
//// inv_gamma_lpdf_by_chunks, declared (the form of the beta_lpdf_by_chunks declaration): included by
//// stan/math/prim/prob/inv_gamma_lpdf.hpp after Stan's own includes; defined in functions/inv_gamma_lpdf.hpp, included
//// after the engine (operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> inv_gamma_lpdf_by_chunks(const T_y& y,
                                                                    const T_shape& alpha,
                                                                    const T_scale& beta);

}  // namespace chunked_functions
}  // namespace nico
