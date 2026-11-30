#pragma once
//// (what stan/math/prim/fun/head.hpp reads to run itself chunk by chunk; defined in functions/head.hpp; the route's
////  tests a_rearrangement_takes and rearrangement_runs_by_chunks are declared in declarations_of_open_rows_batch_1.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>

namespace nico {
namespace chunked_functions {

template <typename R, typename X>
R head_by_chunks(const X& v,
                 const long n);

}  // namespace chunked_functions
}  // namespace nico
