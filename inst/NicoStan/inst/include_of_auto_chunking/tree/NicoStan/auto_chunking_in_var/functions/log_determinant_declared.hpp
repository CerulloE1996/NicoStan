#pragma once
//// (what stan/math/prim/fun/log_determinant.hpp and stan/math/rev/fun/log_determinant.hpp read to run themselves chunk
////  by chunk; defined in functions/log_determinant.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (m a square matrix (of vars: a var back; of numbers: a double back) of more than min(50, chunk_size) elements)
template <typename T>
std::conditional_t<stan::is_var<stan::scalar_type_t<std::decay_t<T>>>::value, stan::math::var, double>
log_determinant_by_chunks(const T& m);

}  // namespace chunked_functions
}  // namespace nico
