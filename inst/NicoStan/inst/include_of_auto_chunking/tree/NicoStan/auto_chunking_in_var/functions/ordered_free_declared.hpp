#pragma once
//// (what stan/math/prim/constraint/ordered_free.hpp reads to run ordered_free chunk by chunk; defined in
////  functions/ordered_free.hpp)
#include <NicoStan/auto_chunking_in_var/functions/ordered_constrain_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the N ordered values, a plain column of vars, read by chunks (gate: ordered_runs_by_chunks); the free x
////  returned holds no rows of its own: a handle onto the engine's operation over the two stores of the evaluation)
template <typename T>
stan::plain_type_t<T> ordered_free_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
