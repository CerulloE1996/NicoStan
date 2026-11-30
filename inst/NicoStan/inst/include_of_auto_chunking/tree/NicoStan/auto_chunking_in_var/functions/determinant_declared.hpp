#pragma once
//// (what stan/math/rev/fun/determinant.hpp reads to run itself chunk by chunk; defined in functions/determinant.hpp,
////  included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (m a square matrix of vars of more than min(50, chunk_size) elements)
template <typename T>
stan::math::var determinant_by_chunks(const T& m);

}  // namespace chunked_functions
}  // namespace nico
