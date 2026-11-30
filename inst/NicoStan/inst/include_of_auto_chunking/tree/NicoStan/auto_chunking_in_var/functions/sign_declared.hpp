#pragma once
//// (what stan/math/prim/fun/sign.hpp reads to run sign of a column of vars; defined in functions/sign.hpp, agent 088,
////  25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace nico {
namespace chunked_functions {

//// (x a plain column of vars: its n signs, Stan's own int of each element, in the storage made once and given as a
////  view; a column of no more than min(50, chunk_size) rows, or no evaluation running, on Stan's arena)
template <typename T>
Eigen::Map<const Eigen::Matrix<int, -1, 1>> sign_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
