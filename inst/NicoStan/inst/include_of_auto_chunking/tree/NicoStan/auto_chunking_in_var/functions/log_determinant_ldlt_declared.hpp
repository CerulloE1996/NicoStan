#pragma once
//// (what stan/math/prim/fun/log_determinant_ldlt.hpp and stan/math/rev/fun/log_determinant_ldlt.hpp read to run
////  themselves chunk by chunk; defined in functions/log_determinant_ldlt.hpp, included after the engine; agent 090)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <type_traits>
#include <utility>

namespace nico {
namespace chunked_functions {

//// (A an LDLT_factor of a matrix of more than min(50, chunk_size) elements: of vars, a var back; of numbers, a double)
template <typename F>
std::conditional_t<stan::is_var<stan::scalar_type_t<std::decay_t<decltype(std::declval<F&>().matrix())>>>::value,
                   stan::math::var, double>
log_determinant_ldlt_by_chunks(F& A);

}  // namespace chunked_functions
}  // namespace nico
