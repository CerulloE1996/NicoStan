#pragma once
//// (what stan/math/prim/prob/wishart_lpdf.hpp reads to run itself chunk by chunk; defined in
////  functions/wishart_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (W and S: plain K x K matrices of numbers or of vars, the route's matrix operands; nu a number or a var)
template <typename T>
struct is_a_plain_square_operand_of_wishart {

      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<D, Eigen::Matrix<double, -1, -1>>::value
                                    || std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                    || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                                    || std::is_same<D, Eigen::Matrix<stan::math::var, -1, -1>>::value;

};

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> wishart_lpdf_by_chunks(const T_y& W,
                                                                const T_dof& nu,
                                                                const T_scale& S);

}  // namespace chunked_functions
}  // namespace nico
