#ifndef STAN_MATH_PRIM_PROB_BERNOULLI_LOGIT_RNG_HPP
#define STAN_MATH_PRIM_PROB_BERNOULLI_LOGIT_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <boost/random/bernoulli_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_logit_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return a Bernoulli random variate with logit-parameterized chance of success
 * using the specified random number generator.
 *
 * t can be a scalar or a one-dimensional container.
 *
 * @tparam T_t type of logit-parameterized chance of success parameter
 * @tparam RNG type of random number generator
 * @param t (Sequence of) logit-parameterized chance of success parameter(s)
 * @param rng random number generator
 * @return (Sequence of) Bernoulli random variate(s)
 * @throw std::domain_error if logit-parameterized chance of success parameter
 * is not finite
 */
template <typename T_t, class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of draws given as a view of them in the storage made once: functions/bernoulli_logit_rng.hpp; a number as Stan)
inline ::nico::chunked_functions::result_of_an_rng_t<typename VectorBuilder<true, int, T_t>::type>
bernoulli_logit_rng(
#else
inline typename VectorBuilder<true, int, T_t>::type bernoulli_logit_rng(
#endif
    const T_t& t, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<
                    typename VectorBuilder<true, int, T_t>::type>::value) {
    return ::nico::chunked_functions::bernoulli_logit_rng_into_storage_made_once(t, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> typename VectorBuilder<true, int, T_t>::type {
#endif

  using boost::bernoulli_distribution;
  using boost::variate_generator;
  ref_type_t<T_t> t_ref = t;
  check_finite("bernoulli_logit_rng", "Logit transformed probability parameter",
               t_ref);

  scalar_seq_view<T_t> t_vec(t_ref);
  size_t N = stan::math::size(t);
  VectorBuilder<true, int, T_t> output(N);

  for (size_t n = 0; n < N; ++n) {
    variate_generator<RNG&, bernoulli_distribution<> > bernoulli_rng(
        rng, bernoulli_distribution<>(inv_logit(t_vec[n])));
    output[n] = bernoulli_rng();
  }

  return output.data();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(t), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_logit_rng>(t, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_logit_rng, false>(
          [](const auto&... nico_a) { return bernoulli_logit_rng(nico_a...); }, t, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(t), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bernoulli_logit_rng(nico_a...); }(t, rng));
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
