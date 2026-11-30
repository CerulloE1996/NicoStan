#pragma once
//// (what stan/math/rev/fun/squared_distance.hpp reads to run itself chunk by chunk; defined in
////  functions/squared_distance.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v1, typename T_v2>
stan::math::var squared_distance_by_chunks(const T_v1& v1, const T_v2& v2);

}  // namespace chunked_functions
}  // namespace nico
