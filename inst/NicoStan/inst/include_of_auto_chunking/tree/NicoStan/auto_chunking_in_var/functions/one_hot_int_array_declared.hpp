#pragma once
//// (what stan/math/prim/fun/one_hot_int_array.hpp reads to fill itself in storage made once; defined in
////  functions/one_hot_int_array.hpp, agent 056 of the one worker, 25 Nov 2026)
#include <vector>

namespace nico {
namespace chunked_functions {

inline const std::vector<int>& one_hot_int_array_by_chunks(const int K,
                                                          const int k);

}  // namespace chunked_functions
}  // namespace nico
