#pragma once

//
// -| ---------  nico_std_normal_lcdf(x) = log Phi(x) and nico_std_normal_lccdf(x) = log(1 - Phi(x)) = log Phi(-x)
//
//// of a real, data or parameter, as Stan's std_normal_lcdf and std_normal_lccdf of a real: NicoSIMD's own log Phi
//// (nico_log_Phi of stan_external_scalar_functions.hpp, its lower tail by the inverse Mills ratio), the value and
//// the partial in one callback for a parameter.
//     Declared as   real nico_std_normal_lcdf(real x);
//                   real nico_std_normal_lccdf(real x);
//

#include <ostream>
#include <type_traits>

#include "stan_external_scalar_functions.hpp"

namespace nico::math {

template <typename T_x,
          stan::require_arithmetic_t<T_x>* = nullptr>
inline double nico_std_normal_lcdf(const T_x x,
                                   std::ostream* pstream__) {

    return nico_log_Phi(static_cast<double>(x), pstream__);

}

inline stan::math::var nico_std_normal_lcdf(const stan::math::var& x,
                                            std::ostream* pstream__) {

    return nico_log_Phi(x, pstream__);

}

template <typename T_x,
          stan::require_arithmetic_t<T_x>* = nullptr>
inline double nico_std_normal_lccdf(const T_x x,
                                    std::ostream* pstream__) {

    return nico_log_Phi(-static_cast<double>(x), pstream__);

}

// (the partial of x is minus that of log Phi at -x)
inline stan::math::var nico_std_normal_lccdf(const stan::math::var& x,
                                             std::ostream* /*pstream__*/) {

    const double value = nico::math::nico_log_Phi(-x.val());
    const double partial = nico::math::nico_dlog_Phi_dx(-x.val());
    return stan::math::make_callback_var(value, [x, partial](auto& result_node) mutable {

        x.adj() -= result_node.adj() * partial;

    });

}

}  // namespace nico::math

using nico::math::nico_std_normal_lcdf;
using nico::math::nico_std_normal_lccdf;
