#pragma once
//// (what stan/math/prim/fun/mdivide_right_tri.hpp reads to run mdivide_right_tri<TriView>(b, A) chunk by chunk; defined
////  in functions/mdivide_right_tri.hpp, agent 101, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once_declared.hpp>

namespace nico {
namespace chunked_functions {

template <Eigen::UpLoType TriView, typename Plain, typename TB, typename TA>
result_of_rows_solved_t<Plain> mdivide_right_tri_by_chunks(const TB& b,
                                                           const TA& A);

}  // namespace chunked_functions
}  // namespace nico
