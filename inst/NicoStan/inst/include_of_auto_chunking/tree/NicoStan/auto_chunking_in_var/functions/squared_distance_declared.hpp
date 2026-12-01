#pragma once
//// (what stan/math/rev/fun/squared_distance.hpp reads to run itself chunk by chunk; defined in
////  functions/squared_distance.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v1, typename T_v2>
stan::math::var squared_distance_by_chunks(const T_v1& v1, const T_v2& v2);

template <typename T>
inline constexpr bool is_contiguous_vector_for_squared_distance() {
      return std::is_same<std::decay_t<T>, stan::math::var_value<Eigen::Matrix<double, -1, 1>>>::value
             || std::is_same<std::decay_t<T>, stan::math::var_value<Eigen::Matrix<double, 1, -1>>>::value
             || std::is_same<std::decay_t<T>, Eigen::Matrix<double, -1, 1>>::value
             || std::is_same<std::decay_t<T>, Eigen::Matrix<double, 1, -1>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
             || std::is_same<std::decay_t<T>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value;
}

template <typename T1, typename T2>
stan::math::var squared_distance_var_vec_by_chunks(const T1& A, const T2& B);

}  // namespace chunked_functions
}  // namespace nico
