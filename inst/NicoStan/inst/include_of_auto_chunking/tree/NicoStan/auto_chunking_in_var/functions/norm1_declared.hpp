#pragma once
//// (what stan/math/prim/fun/norm1.hpp and stan/math/rev/fun/norm1.hpp read to run themselves chunk by chunk;
////  defined in functions/norm1.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v>
stan::return_type_t<T_v> norm1_by_chunks(const T_v& v);

}  // namespace chunked_functions
}  // namespace nico
