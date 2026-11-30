#pragma once
//// double_exponential_lpdf_by_chunks, declared for stan/math/prim/prob/double_exponential_lpdf.hpp (included after
//// Stan's own includes); defined in functions/double_exponential_lpdf.hpp, included after the engine (operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> double_exponential_lpdf_by_chunks(const T_y& y,
                                                                           const T_loc& mu,
                                                                           const T_scale& sigma);

}  // namespace chunked_functions
}  // namespace nico
