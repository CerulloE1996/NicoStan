#pragma once
//// binomial_logit_glm_lpmf run chunk by chunk: declared here, included by stan/math/prim/prob/binomial_logit_glm_lpmf.hpp
//// after Stan's own includes; defined in functions/binomial_logit_glm_lpmf.hpp, included after the engine.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_glm_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (n and N integers, x data read in place, alpha and beta plain, at least one of them of vars)
template <typename T_n, typename T_N, typename T_x, typename T_alpha, typename T_beta>
struct binomial_logit_glm_lpmf_takes {

      static constexpr bool value = holds_integers<T_n>::value && holds_integers<T_N>::value
          && is_a_data_matrix_read_in_place<T_x>::value && is_a_plain_operand<T_alpha>::value
          && is_a_plain_operand<T_beta>::value && !stan::is_constant_all<T_alpha, T_beta>::value;

};

template <bool propto, typename T_n, typename T_N, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> binomial_logit_glm_lpmf_by_chunks(const T_n& n,
                                                                            const T_N& N,
                                                                            const T_x& x,
                                                                            const T_alpha& alpha,
                                                                            const T_beta& beta);

}  // namespace chunked_functions
}  // namespace nico
