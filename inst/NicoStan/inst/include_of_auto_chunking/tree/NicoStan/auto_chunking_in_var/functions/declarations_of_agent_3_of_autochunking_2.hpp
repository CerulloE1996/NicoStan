#pragma once
//// What the Stan Math density files of agent 3 of Autochunking #2 read to run themselves chunk by chunk (his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared here, included by each density's file after Stan's own
//// includes, beside declarations_of_the_functions_run_by_chunks.hpp; defined in functions/<name>.hpp, included after
//// the engine through functions/included_by_agent_3_of_autochunking_2.hpp.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lcdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha);
template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lpdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha);
template <typename T_y>
stan::return_type_t<T_y> std_normal_cdf_by_chunks(const T_y& y);
template <typename T_y>
stan::return_type_t<T_y> std_normal_lccdf_by_chunks(const T_y& y);
template <typename T_y>
stan::return_type_t<T_y> std_normal_lcdf_by_chunks(const T_y& y);
template <bool propto, typename T_y>
stan::return_type_t<T_y> std_normal_lpdf_by_chunks(const T_y& y);
template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_cdf_by_chunks(const T_y& y,
                                                                         const T_dof& nu,
                                                                         const T_loc& mu,
                                                                         const T_scale& sigma);
template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lccdf_by_chunks(const T_y& y,
                                                                           const T_dof& nu,
                                                                           const T_loc& mu,
                                                                           const T_scale& sigma);
template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lcdf_by_chunks(const T_y& y,
                                                                          const T_dof& nu,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma);
template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lpdf_by_chunks(const T_y& y,
                                                                          const T_dof& nu,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma);

template <bool propto, typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_lpdf_by_chunks(const T_y& y,
                                                               const T_low& alpha,
                                                               const T_high& beta);
template <typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_cdf_by_chunks(const T_y& y,
                                                              const T_low& alpha,
                                                              const T_high& beta);
template <typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_lcdf_by_chunks(const T_y& y,
                                                               const T_low& alpha,
                                                               const T_high& beta);
template <typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_lccdf_by_chunks(const T_y& y,
                                                                const T_low& alpha,
                                                                const T_high& beta);
template <bool propto, typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lpdf_by_chunks(const T_y& y,
                                                                  const T_shape& alpha,
                                                                  const T_scale& sigma);

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_cdf_by_chunks(const T_y& y,
                                                                 const T_shape& alpha,
                                                                 const T_scale& sigma);
template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lcdf_by_chunks(const T_y& y,
                                                                  const T_shape& alpha,
                                                                  const T_scale& sigma);
template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lccdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_scale& sigma);
template <bool propto, typename T_y, typename T_a, typename T_t0, typename T_w, typename T_v, typename T_sv>
stan::return_type_t<T_y, T_a, T_t0, T_w, T_v, T_sv> wiener5_lpdf_by_chunks(const T_y& y,
                                                                            const T_a& a,
                                                                            const T_t0& t0,
                                                                            const T_w& w,
                                                                            const T_v& v,
                                                                            const T_sv& sv,
                                                                            const double& precision_derivatives);

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> von_mises_lpdf_by_chunks(const T_y& y,
                                                                  const T_loc& mu,
                                                                  const T_scale& kappa);

}  // namespace chunked_functions
}  // namespace nico
