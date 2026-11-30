#pragma once
//// (what stan/math/prim/prob/chi_square_lccdf.hpp reads to run itself chunk by chunk; defined in
////  functions/chi_square_lccdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> chi_square_lccdf_by_chunks(const T_y& y,
                                                           const T_dof& nu);

}  // namespace chunked_functions
}  // namespace nico
