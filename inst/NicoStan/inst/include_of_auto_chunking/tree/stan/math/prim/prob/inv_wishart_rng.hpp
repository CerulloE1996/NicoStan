#ifndef STAN_MATH_PRIM_PROB_INV_WISHART_RNG_HPP
#define STAN_MATH_PRIM_PROB_INV_WISHART_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/prob/wishart_rng.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
#endif

namespace stan {
namespace math {

template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the K x K draw given as a view of it in the storage made once: functions/inv_wishart_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, -1>>
inv_wishart_rng(double nu, const Eigen::Matrix<double, -1, -1>& S,
#else
inline Eigen::Matrix<double, -1, -1> inv_wishart_rng(double nu, const Eigen::Matrix<double, -1, -1>& S,
#endif
                                       RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, -1>>::value) {
    return ::nico::chunked_functions::inv_wishart_rng_into_storage_made_once(nu, S, rng);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_wishart_rng", static_cast<long>(S.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif

  static constexpr const char* function = "inv_wishart_rng";
  index_type_t<Eigen::Matrix<double, -1, -1>> k = S.rows();
  check_greater(function, "degrees of freedom > dims - 1", nu, k - 1);
  check_square(function, "scale parameter", S);
  check_symmetric(function, "scale parameter", S);

  Eigen::Matrix<double, -1, -1> S_inv = Eigen::Matrix<double, -1, -1>::Identity(k, k);
  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> ldlt_of_S = S.ldlt();
  check_pos_definite("inv_wishart_rng", "scale parameter", ldlt_of_S);
  S_inv = ldlt_of_S.solve(S_inv);
  Eigen::Matrix<double, -1, -1> asym = inverse_spd(wishart_rng(nu, S_inv, rng));
  return 0.5 * (asym.transpose() + asym);  // ensure symmetry

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(nu), decltype(S), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_wishart_rng>(nu, S, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_wishart_rng, false>(
          [](const auto&... nico_a) { return inv_wishart_rng(nico_a...); }, nu, S, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(nu), decltype(S), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_wishart_rng(nico_a...); }(nu, S, rng));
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
