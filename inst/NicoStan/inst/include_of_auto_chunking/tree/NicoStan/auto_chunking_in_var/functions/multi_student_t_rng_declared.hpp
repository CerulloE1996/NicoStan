#pragma once
//// (what stan/math/prim/prob/multi_student_t_rng.hpp reads to write its draws into the storage made once; defined in
////  functions/multi_student_t_rng.hpp, agent 104)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_loc, class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, 1>> multi_student_t_rng_into_storage_made_once(
    const double nu, const T_loc& mu, const Eigen::Matrix<double, -1, -1>& S, RNG& rng);

template <typename Column, typename T_loc, class RNG>
inline const std::vector<Column>& multi_student_t_rng_of_an_array_into_storage_made_once(
    const double nu, const T_loc& mu, const Eigen::Matrix<double, -1, -1>& S, RNG& rng);

}  // namespace chunked_functions
}  // namespace nico
