#ifndef STAN_MATH_PRIM_FUN_CSR_U_TO_Z
#define STAN_MATH_PRIM_FUN_CSR_U_TO_Z
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stdexcept>
#include <vector>

namespace stan {
namespace math {

/** \addtogroup csr_format
 *  @{
 */

/**
 * Return the z vector computed from the specified u vector at the
 * index for the z vector.
 *
 * @param[in] u U vector.
 * @param[in] i Index into resulting z vector.
 * @return z[i] where z is conversion from u.
 * @throw std::domain_error if u is zero length.
 * @throw std::out_of_range if i is out of range.
 */
inline int csr_u_to_z(const std::vector<int>& u, int i) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif
  check_range("csr_u_to_z", "i", u.size(), i + 1, "index out of range");
  return u[i + 1] - u[i];
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(u), decltype(i)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_csr_u_to_z>(u, i)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_csr_u_to_z, false>(
          [](const auto&... nico_a) { return csr_u_to_z(nico_a...); }, u, i);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(u), decltype(i)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return csr_u_to_z(nico_a...); }(u, i));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
