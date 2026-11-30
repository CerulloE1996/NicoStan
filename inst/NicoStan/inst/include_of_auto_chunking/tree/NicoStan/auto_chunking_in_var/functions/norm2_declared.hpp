#pragma once
//// (what stan/math/prim/fun/norm2.hpp and stan/math/rev/fun/norm2.hpp read to run themselves chunk by chunk;
////  defined in functions/norm2.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v>
stan::return_type_t<T_v> norm2_by_chunks(const T_v& v);

}  // namespace chunked_functions
}  // namespace nico
