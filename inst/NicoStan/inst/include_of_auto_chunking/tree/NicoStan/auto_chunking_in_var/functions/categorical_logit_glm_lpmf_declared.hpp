#pragma once
//// categorical_logit_glm_lpmf run chunk by chunk: declared here, included by
//// stan/math/prim/prob/categorical_logit_glm_lpmf.hpp after Stan's own includes; defined in
//// functions/categorical_logit_glm_lpmf.hpp, included after the engine.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_glm_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y integers, x data read in place, alpha a plain column, beta a plain matrix, at least one of them of vars)
template <typename T_y, typename T_x, typename T_alpha, typename T_beta>
struct categorical_logit_glm_lpmf_takes {

      static constexpr bool value = holds_integers<T_y>::value && is_a_data_matrix_read_in_place<T_x>::value
          && is_a_plain_operand<T_alpha>::value && !stan::is_stan_scalar<T_alpha>::value
          && is_a_plain_matrix<T_beta>::value && !stan::is_constant_all<T_alpha, T_beta>::value;

};

template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> categorical_logit_glm_lpmf_by_chunks(const T_y& y,
                                                                               const T_x& x,
                                                                               const T_alpha& alpha,
                                                                               const T_beta& beta);

}  // namespace chunked_functions
}  // namespace nico
