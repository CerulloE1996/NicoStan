#pragma once
//// (what stan/math/prim/prob/bernoulli_lccdf.hpp reads to run itself chunk by chunk; defined in functions/bernoulli_lccdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_lccdf_by_chunks(const T_n& n,
                                                      const T_prob& theta);

}  // namespace chunked_functions
}  // namespace nico
