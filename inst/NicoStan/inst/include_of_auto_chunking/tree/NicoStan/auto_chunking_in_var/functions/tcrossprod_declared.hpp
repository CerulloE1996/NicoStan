#pragma once
//// (what stan/math/prim/fun/tcrossprod.hpp and stan/math/rev/fun/tcrossprod.hpp read to run themselves chunk by chunk;
////  defined in functions/tcrossprod.hpp (agent 087, 25 Nov, moved there from functions/multiply.hpp by #2's ruling 4);
////  of numbers the K x K result is a view of the storage made once; of vars a var_value, or a plain matrix of vars held
////  over the two stores of the evaluation)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T>
constexpr bool tcrossprod_takes();
template <typename M, typename T>
Eigen::Map<M> tcrossprod_of_numbers_by_chunks(const T& x);
template <typename T>
auto tcrossprod_of_vars_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
