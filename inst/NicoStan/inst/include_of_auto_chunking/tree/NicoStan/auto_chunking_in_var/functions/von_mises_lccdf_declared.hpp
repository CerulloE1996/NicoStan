#pragma once
//// (what stan/math/prim/prob/von_mises_lccdf.hpp reads to run itself chunk by chunk; defined in
////  functions/von_mises_lccdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_lccdf_by_chunks(const T_x& x,
                                                             const T_mu& mu,
                                                             const T_k& k);

}  // namespace chunked_functions
}  // namespace nico
