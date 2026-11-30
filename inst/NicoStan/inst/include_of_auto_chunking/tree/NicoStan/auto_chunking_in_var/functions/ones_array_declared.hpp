#pragma once
//// (what stan/math/prim/fun/ones_array.hpp reads to fill itself chunk by chunk; defined in functions/ones_array.hpp,
////  agent 056 of the one worker, 25 Nov 2026)
#include <vector>

namespace nico {
namespace chunked_functions {

inline const std::vector<double>& ones_array_by_chunks(const int K);

}  // namespace chunked_functions
}  // namespace nico
