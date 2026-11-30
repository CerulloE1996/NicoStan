#pragma once
//// (what stan/math/rev/fun/hypergeometric_pFq.hpp reads to run itself chunk by chunk; defined in
////  functions/hypergeometric_pFq.hpp, agent 104)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename Ta, typename Tb, typename Tz>
stan::math::var hypergeometric_pFq_by_chunks(const Ta& a,
                                             const Tb& b,
                                             const Tz& z);

}  // namespace chunked_functions
}  // namespace nico
