#pragma once
//// (what stan/math/prim/prob/beta_proportion_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/beta_proportion_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_prec>
stan::return_type_t<T_y, T_loc, T_prec> beta_proportion_lpdf_by_chunks(const T_y& y,
                                                                       const T_loc& mu,
                                                                       const T_prec& kappa);

}  // namespace chunked_functions
}  // namespace nico
