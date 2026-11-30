#pragma once
//// (what stan/math/prim/fun/add_diag.hpp reads to run itself chunk by chunk; defined in functions/add_diag.hpp;
////  Result is stock's own return type, Eigen::Matrix<return_type_t<T_m, T_a>, -1, -1>, given by the wiring)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename Result, typename T_m, typename T_a>
Result add_diag_by_chunks(const T_m& mat,
                          const T_a& to_add);

}  // namespace chunked_functions
}  // namespace nico
