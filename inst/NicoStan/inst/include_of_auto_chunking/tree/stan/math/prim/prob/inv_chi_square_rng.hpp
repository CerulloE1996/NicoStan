#ifndef STAN_MATH_PRIM_PROB_INV_CHI_SQUARE_RNG_HPP
#define STAN_MATH_PRIM_PROB_INV_CHI_SQUARE_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <boost/random/chi_squared_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/inv_chi_square_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a pseudorandom inverse chi squared variate with the nu
 * degrees of freedom using the specified random number generator.
 *
 * nu can be a scalar or a one-dimensional container.
 *
 * @tparam T_deg Type of degrees of freedom parameter
 * @tparam RNG class of random number generator
 * @param nu (Sequence of) positive degrees of freedom parameter(s)
 * @param rng random number generator
 * @return (Sequence of) inverse chi squared random variate(s)
 * @throw std::domain_error if nu is nonpositive
 */
template <typename T_deg, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/inv_chi_square_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, double, T_deg>::type>
inv_chi_square_rng(
#else
inline typename VectorBuilder<true, double, T_deg>::type inv_chi_square_rng(
#endif
    const T_deg& nu, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, double, T_deg>::type>::value) {
    return ::nico::chunked_functions::inv_chi_square_rng_into_storage_made_once(nu, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, double, T_deg>::type {
#endif

  using boost::variate_generator;
  using boost::random::chi_squared_distribution;
  using T_nu_ref = ref_type_t<T_deg>;
  static constexpr const char* function = "inv_chi_square_rng";
  T_nu_ref nu_ref = nu;
  check_positive_finite(function, "Degrees of freedom parameter", nu_ref);

  scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
  size_t N = stan::math::size(nu);
  VectorBuilder<true, double, T_deg> output(N);

  for (size_t n = 0; n < N; ++n) {
    variate_generator<RNG&, chi_squared_distribution<> > chi_square_rng(
        rng, chi_squared_distribution<>(nu_vec[n]));
    output[n] = 1 / chi_square_rng();
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(nu), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_rng>(nu, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_rng, false>(
          [](const auto&... nico_a) { return inv_chi_square_rng(nico_a...); }, nu, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(nu), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_chi_square_rng(nico_a...); }(nu, rng));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
