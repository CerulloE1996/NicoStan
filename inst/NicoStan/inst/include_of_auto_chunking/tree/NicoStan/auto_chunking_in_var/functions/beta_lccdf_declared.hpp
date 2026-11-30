#pragma once
//// (what stan/math/prim/prob/beta_lccdf.hpp reads to run itself chunk by chunk; defined in functions/beta_lccdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_scale_succ, typename T_scale_fail>
stan::return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lccdf_by_chunks(const T_y& y,
                                                                          const T_scale_succ& alpha,
                                                                          const T_scale_fail& beta_param);

}  // namespace chunked_functions
}  // namespace nico
