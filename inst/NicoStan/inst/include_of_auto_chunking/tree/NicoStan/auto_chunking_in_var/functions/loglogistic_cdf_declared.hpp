#pragma once
//// loglogistic_cdf_by_chunks, declared (the form of the beta_lpdf_by_chunks declaration): included by
//// stan/math/prim/prob/loglogistic_cdf.hpp after Stan's own includes; defined in functions/loglogistic_cdf.hpp,
//// included after the engine (operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> loglogistic_cdf_by_chunks(const T_y& y,
                                                                     const T_scale& alpha,
                                                                     const T_shape& beta);

}  // namespace chunked_functions
}  // namespace nico
