#pragma once
//// (what stan/math/prim/prob/gaussian_dlm_obs_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/gaussian_dlm_obs_lpdf.hpp, cut GD1)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf_declared.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (the plain types the route takes: a matrix of vars or of numbers, or a Map of numbers, as multi_gp_lpdf.hpp's gate)
template <typename T>
constexpr bool the_dlm_reads_a_plain_matrix() {

      return std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value
             || std::is_same<std::decay_t<T>, Eigen::Matrix<double, -1, -1>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value;

}

template <typename T>
constexpr bool the_dlm_reads_a_plain_column() {

      return std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
             || std::is_same<std::decay_t<T>, Eigen::Matrix<double, -1, 1>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value;

}

template <bool propto, typename T_y, typename T_F, typename T_G, typename T_V, typename T_W, typename T_m0,
          typename T_C0>
stan::return_type_t<T_y, T_F, T_G, T_V, T_W, T_m0, T_C0> gaussian_dlm_obs_lpdf_by_chunks(const T_y& y,
                                                                                       const T_F& F,
                                                                                       const T_G& G,
                                                                                       const T_V& V,
                                                                                       const T_W& W,
                                                                                       const T_m0& m0,
                                                                                       const T_C0& C0);

//// (cut GD1 b: V a matrix, stock's first overload)
template <bool propto, typename T_y, typename T_F, typename T_G, typename T_V, typename T_W, typename T_m0,
          typename T_C0>
stan::return_type_t<T_y, T_F, T_G, T_V, T_W, T_m0, T_C0> gaussian_dlm_obs_lpdf_with_a_matrix_V_by_chunks(const T_y& y,
                                                                                                       const T_F& F,
                                                                                                       const T_G& G,
                                                                                                       const T_V& V,
                                                                                                       const T_W& W,
                                                                                                       const T_m0& m0,
                                                                                                       const T_C0& C0);

}  // namespace chunked_functions
}  // namespace nico
