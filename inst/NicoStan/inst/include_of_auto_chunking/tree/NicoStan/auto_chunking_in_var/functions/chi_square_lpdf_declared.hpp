#pragma once
//// chi_square_lpdf_by_chunks, declared for stan/math/prim/prob/chi_square_lpdf.hpp (included after Stan's own includes);
//// defined in functions/chi_square_lpdf.hpp, included after the engine (operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> chi_square_lpdf_by_chunks(const T_y& y,
                                                          const T_dof& nu);

}  // namespace chunked_functions
}  // namespace nico
