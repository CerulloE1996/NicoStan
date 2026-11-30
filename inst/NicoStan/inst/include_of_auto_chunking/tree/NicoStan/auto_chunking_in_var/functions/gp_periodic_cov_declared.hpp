#pragma once
//// (what stan/math/prim/fun/gp_periodic_cov.hpp and stan/math/rev/fun/gp_periodic_cov.hpp read to run themselves
////  chunk by chunk; defined in functions/gp_periodic_cov.hpp, on the shared route of functions/gp_matern32_cov.hpp)
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename R, typename T_x, typename T_sigma, typename T_l, typename T_p>
R gp_periodic_cov_by_chunks(const std::vector<T_x>& x,
                            const T_sigma& sigma,
                            const T_l& l,
                            const T_p& p);
//// (agent 087, 25 Nov: the prim forms, Stan's own element through the chunked routes, no hand partials)
template <typename R, typename T_x, typename T_sigma, typename T_l, typename T_p>
R gp_periodic_cov_of_the_prim_forms_by_chunks(const std::vector<T_x>& x,
                                              const T_sigma& sigma,
                                              const T_l& l,
                                              const T_p& p);

}  // namespace chunked_functions
}  // namespace nico
