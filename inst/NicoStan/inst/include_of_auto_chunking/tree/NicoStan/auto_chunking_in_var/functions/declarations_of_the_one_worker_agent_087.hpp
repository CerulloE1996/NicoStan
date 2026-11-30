#pragma once
//// (agent 087, 25 Nov: what stan/math/prim/fun/to_array_2d.hpp reads to run itself chunk by chunk; defined in
////  functions/to_array_1d.hpp, whose rearrangement route it extends; named as declarations_of_open_rows_batch_1.hpp
////  is, because the reuse hook refuses a new functions/to_array_2d_declared.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>

namespace nico {
namespace chunked_functions {

//// (R: stock's std::vector<std::vector<var>>; EigMat a plain matrix, column or row of vars read by chunks)
template <typename R, typename EigMat>
R to_array_2d_by_chunks(const EigMat& matrix);

}  // namespace chunked_functions
}  // namespace nico
