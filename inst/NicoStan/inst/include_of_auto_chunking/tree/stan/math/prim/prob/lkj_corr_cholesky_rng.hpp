#ifndef STAN_MATH_PRIM_PROB_LKJ_CORR_CHOLESKY_RNG_HPP
#define STAN_MATH_PRIM_PROB_LKJ_CORR_CHOLESKY_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>
#include <stan/math/prim/fun/read_corr_L.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_cholesky_rng.hpp>
#endif

namespace stan {
namespace math {

template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the K x K draw given as a view of it in the storage made once: functions/lkj_corr_cholesky_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, -1>>
lkj_corr_cholesky_rng(size_t K, double eta, RNG& rng) {
#else
inline Eigen::Matrix<double, -1, -1> lkj_corr_cholesky_rng(size_t K, double eta, RNG& rng) {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, -1>>::value) {
    return ::nico::chunked_functions::lkj_corr_cholesky_rng_into_storage_made_once(K, eta, rng);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lkj_corr_cholesky_rng", static_cast<long>(K * K));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif

  static constexpr const char* function = "lkj_corr_cholesky_rng";
  check_positive(function, "Shape parameter", eta);

  Eigen::Array<double, -1, 1> CPCs((K * (K - 1)) / 2);
  double alpha = eta + 0.5 * (K - 1);
  unsigned int count = 0;
  for (size_t i = 0; i < (K - 1); i++) {
    alpha -= 0.5;
    for (size_t j = i + 1; j < K; j++) {
      CPCs(count) = 2.0 * beta_rng(alpha, alpha, rng) - 1.0;
      count++;
    }
  }
  return read_corr_L(CPCs, K);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(K), decltype(eta), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_cholesky_rng>(K, eta, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_cholesky_rng, false>(
          [](const auto&... nico_a) { return lkj_corr_cholesky_rng(nico_a...); }, K, eta, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(K), decltype(eta), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_corr_cholesky_rng(nico_a...); }(K, eta, rng));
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
