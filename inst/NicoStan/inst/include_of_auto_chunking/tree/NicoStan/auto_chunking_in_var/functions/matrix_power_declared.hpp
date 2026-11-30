#pragma once
//// (what stan/math/rev/fun/matrix_power.hpp reads to run itself chunk by chunk; defined in functions/matrix_power.hpp,
////  included after the engine; agent 090)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T>
inline bool square_matrix_runs_by_chunks(const T& m);

//// (M a square matrix of vars of more than min(50, chunk_size) elements, n >= 0)
template <typename T>
inline stan::plain_type_t<T> matrix_power_by_chunks(const T& M,
                                                    const int n);

}  // namespace chunked_functions
}  // namespace nico
