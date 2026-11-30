#pragma once
//// The declaration of distance_by_chunks (functions/distance.hpp), for the wiring in stan/math/prim/fun/distance.hpp.
//// Agent 032, 25 Nov.
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_v1, typename T_v2>
stan::math::var distance_by_chunks(const T_v1& v1,
                                   const T_v2& v2);

}  // namespace chunked_functions
}  // namespace nico
