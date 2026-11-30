#pragma once
//// (what stan/math/prim/prob/hmm_marginal.hpp reads to run itself chunk by chunk; defined in
////  functions/hmm_marginal.hpp, agent 088, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

//// (log_omegas a K x (N + 1) plain matrix and Gamma a K x K plain matrix, each of numbers or of vars, rho a plain column
////  of K numbers or vars, at least one of vars; the forward and backward passes over the N + 1 columns column chunk by
////  column chunk, every K-wide column in the store of the evaluation made once)
template <typename T_omega, typename T_Gamma, typename T_rho>
bool hmm_marginal_runs_by_chunks(const T_omega& log_omegas,
                                 const T_Gamma& Gamma,
                                 const T_rho& rho);
template <typename T_omega, typename T_Gamma, typename T_rho>
stan::math::var hmm_marginal_by_chunks(const T_omega& log_omegas,
                                       const T_Gamma& Gamma,
                                       const T_rho& rho);

}  // namespace chunked_functions
}  // namespace nico
