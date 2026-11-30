#ifndef STAN_MATH_PRIM_CONSTRAINT_IDENTITY_CONSTRAIN_HPP
#define STAN_MATH_PRIM_CONSTRAINT_IDENTITY_CONSTRAIN_HPP

#include <stan/math/prim/meta.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/identity_constrain_declared.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the result of applying the identity constraint
 * transform to the input. This promotes the input to the least upper
 * bound of the input types.
 *
 * @tparam Jacobian if `true`, increment log density accumulator with log
 * absolute Jacobian determinant of constraining transform
 * @tparam T type of value to promote
 * @tparam Types Other types.
 * @param[in] x object
 * @return transformed input
 */
template <bool Jacobian = false, typename T, typename... Types,
          require_all_not_var_matrix_t<T, Types...>* = nullptr>
inline auto identity_constrain(T&& x, Types&&... /* args */) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (auto-chunking: a plain column of vars whose result is a column of vars (stan/io/deserializer.hpp's reads with
  ////  an infinite var bound, :1007, :1024, :1043) runs this body chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/identity_constrain.hpp, when its rows are bigger than min(50,
  ////  chunk_size) and read by chunks; the result holds no rows of its own, only handles onto the evaluation's stores)
  using column_of_x = std::decay_t<T>;
  if constexpr (is_eigen_col_vector<column_of_x>::value && is_var<value_type_t<column_of_x>>::value
                && std::is_same<plain_type_t<column_of_x>, column_of_x>::value
                && std::is_same<promote_scalar_t<return_type_t<T, Types...>, T>, column_of_x>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::identity_constrain_by_chunks(x);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "identity_constrain", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return promote_scalar_t<return_type_t<T, Types...>, T>(x);
}

}  // namespace math
}  // namespace stan

#endif
