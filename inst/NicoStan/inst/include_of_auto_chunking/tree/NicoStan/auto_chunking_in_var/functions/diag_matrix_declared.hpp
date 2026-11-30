#pragma once
//// The declaration of diag_matrix_by_chunks (functions/diag_matrix.hpp), for the wiring in
//// stan/math/prim/fun/diag_matrix.hpp. (The files the use-what-exists hook named were opened: stock copies, a test, a
//// .stan signature; none a chunked diag_matrix.) Agent 032, 25 Nov.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename Result, typename T_v>
Result diag_matrix_by_chunks(const T_v& v);

}  // namespace chunked_functions
}  // namespace nico
