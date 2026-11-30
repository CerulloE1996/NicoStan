#pragma once
//// Declares the chunked route of multiply_lower_tri_self_transpose(L) of a plain K x J matrix of vars
//// (functions/multiply_lower_tri_self_transpose.hpp, agent 102, 25 Nov), for the wiring in
//// stan/math/rev/fun/multiply_lower_tri_self_transpose.hpp. Result: Stan's own return type, a K x K matrix of vars that
//// holds no element of its own, only the engine's handles onto its values and adjoints in the store of the evaluation.
namespace nico {
namespace chunked_functions {

template <typename T>
inline bool multiply_lower_tri_self_transpose_runs_by_chunks(const T& L);
template <typename Result, typename T>
inline Result multiply_lower_tri_self_transpose_by_chunks(const T& L);

}  // namespace chunked_functions
}  // namespace nico
