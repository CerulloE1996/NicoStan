#ifndef STAN_MATH_PRIM_PROB_WISHART_RNG_HPP
#define STAN_MATH_PRIM_PROB_WISHART_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/crossprod.hpp>
#include <stan/math/prim/prob/chi_square_rng.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/wishart_rng.hpp>
#endif

namespace stan {
namespace math {

template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the K x K draw given as a view of it in the storage made once: functions/wishart_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, -1>>
wishart_rng(double nu, const Eigen::Matrix<double, -1, -1>& S,
#else
inline Eigen::Matrix<double, -1, -1> wishart_rng(double nu, const Eigen::Matrix<double, -1, -1>& S,
#endif
                                   RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, -1>>::value) {
    return ::nico::chunked_functions::wishart_rng_into_storage_made_once(nu, S, rng);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("wishart_rng", static_cast<long>(S.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif

  static constexpr const char* function = "wishart_rng";
  index_type_t<Eigen::Matrix<double, -1, -1>> k = S.rows();
  check_square(function, "scale parameter", S);
  check_symmetric(function, "scale parameter", S);
  check_greater(function, "degrees of freedom > dims - 1", nu, k - 1);

  Eigen::LLT<Eigen::Matrix<double, -1, -1>> llt_of_S = S.llt();
  check_pos_definite("wishart_rng", "scale parameter", llt_of_S);

  Eigen::Matrix<double, -1, -1> B = Eigen::Matrix<double, -1, -1>::Zero(k, k);
  for (int j = 0; j < k; ++j) {
    for (int i = 0; i < j; ++i) {
      B(i, j) = normal_rng(0, 1, rng);
    }
    B(j, j) = std::sqrt(chi_square_rng(nu - j, rng));
  }
  return crossprod(B * llt_of_S.matrixU());

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(nu), decltype(S), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_rng>(nu, S, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wishart_rng, false>(
          [](const auto&... nico_a) { return wishart_rng(nico_a...); }, nu, S, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(nu), decltype(S), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wishart_rng(nico_a...); }(nu, S, rng));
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
