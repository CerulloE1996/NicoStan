#pragma once
//// (what stan/math/prim/fun/inverse_spd.hpp reads to run inverse_spd(m) chunk by chunk; defined in
////  functions/inverse_spd.hpp, agent 101, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename Plain, typename TA>
result_of_rows_solved_t<Plain> inverse_spd_by_chunks(const TA& m);

}  // namespace chunked_functions
}  // namespace nico
