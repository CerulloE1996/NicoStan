#pragma once
//// categorical_lpmf_by_chunks, declared (the form of categorical_logit_lpmf_declared.hpp): included by
//// stan/math/prim/prob/categorical_lpmf.hpp after Stan's own includes; defined in functions/categorical_lpmf.hpp,
//// included after the engine (operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_prob>
stan::return_type_t<T_prob> categorical_lpmf_by_chunks(const std::vector<int>& ns,
                                                       const T_prob& theta);

}  // namespace chunked_functions
}  // namespace nico
