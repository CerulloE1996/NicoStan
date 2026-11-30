#pragma once
//// The reductions to one var of agent 4 of Autochunking #2 that run chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared here, included by each function's own rev/fun file after
//// Stan's includes, beside the shared declarations; each defined in functions/<name>.hpp, all of them included after
//// the engine by functions/included_by_agent_4_of_autochunking_2.hpp.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v>
stan::math::var dot_self_by_chunks(const T_v& v);
template <typename T_v1, typename T_v2>
stan::math::var dot_product_by_chunks(const T_v1& v1,
                                      const T_v2& v2);
template <typename T_v>
stan::math::var log_sum_exp_by_chunks(const T_v& v);

}  // namespace chunked_functions
}  // namespace nico
