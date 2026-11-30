#ifndef STAN_MATH_PRIM_PROB_BETA_PROPORTION_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_PROPORTION_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_proportion_lccdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the beta log complementary cumulative distribution function
 * for specified probability, location, and precision parameters:
 * beta_proportion_lccdf(y | mu, kappa) = beta_lccdf(y | mu * kappa, (1 -
 * mu) * kappa).  Any arguments other than scalars must be containers of
 * the same size.  With non-scalar arguments, the return is the sum of
 * the log ccdfs with scalars broadcast as necessary.
 *
 * @tparam T_y type of y
 * @tparam T_loc type of location parameter
 * @tparam T_prec type of precision parameter
 * @param y (Sequence of) scalar(s) between zero and one
 * @param mu (Sequence of) location parameter(s)
 * @param kappa (Sequence of) precision parameter(s)
 * @return log probability or sum of log of probabilities
 * @throw std::domain_error if mu is outside (0, 1)
 * @throw std::domain_error if kappa is nonpositive
 * @throw std::domain_error if 1 - y is not a valid probability
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_y, typename T_loc, typename T_prec>
return_type_t<T_y, T_loc, T_prec> beta_proportion_lccdf(const T_y& y,
                                                        const T_loc& mu,
                                                        const T_prec& kappa) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_proportion_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_prec>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, kappa)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(kappa)) {
      return ::nico::chunked_functions::beta_proportion_lccdf_by_chunks(y, mu, kappa);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_prec> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_proportion_lccdf", static_cast<long>(max_size(y, mu, kappa)));
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_prec>;
  using std::exp;
  using std::log;
  using std::pow;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_kappa_ref = ref_type_t<T_prec>;
  static constexpr const char* function = "beta_proportion_lccdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Precision parameter", kappa);
  if (size_zero(y, mu, kappa)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_kappa_ref kappa_ref = kappa;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_positive(function, "Location parameter", mu_ref);
    check_less(function, "Location parameter", mu_ref, 1.0);
    check_positive_finite(function, "Precision parameter", kappa_ref);
    check_bounded(function, "Random variable", y_ref, 0.0, 1.0);
    T_partials_return ccdf_log(0.0);
    auto ops_partials = make_partials_propagator(y_ref, mu_ref, kappa_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_kappa_ref> kappa_vec(kappa_ref);
    const size_t N = max_size(y, mu, kappa);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool k_is_vec = is_vector<T_prec>::value;
    constexpr bool mk_scalar = !mu_is_vec && !k_is_vec;
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    const T_partials_return mu_s = !mu_is_vec ? mu_vec.val(0) : 0.0;
    const T_partials_return k_s = !k_is_vec ? kappa_vec.val(0) : 0.0;
    const T_partials_return mk_s = mk_scalar ? (mu_s * k_s) : 0.0;
    const T_partials_return kmk_s = mk_scalar ? (k_s - mk_s) : 0.0;
    const T_partials_return betafunc_s
        = (mk_scalar && !is_constant_all<T_y, T_loc, T_prec>::value)
              ? beta(mk_s, kmk_s)
              : 0.0;
    const T_partials_return inv_betafunc_s
        = (mk_scalar && !is_constant_all<T_y>::value) ? (1.0 / betafunc_s)
                                                      : 0.0;
    const T_partials_return digamma_mukappa_s
        = (!is_constant_all<T_loc, T_prec>::value && mk_scalar)
              ? digamma(mk_s)
              : 0.0;
    const T_partials_return digamma_kappa_mukappa_s
        = (!is_constant_all<T_loc, T_prec>::value && mk_scalar)
              ? digamma(kmk_s)
              : 0.0;
    const T_partials_return digamma_kappa_s
        = (!is_constant_all<T_loc, T_prec>::value && !k_is_vec) ? digamma(k_s)
                                                                : 0.0;
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dmu(0.0);
    T_partials_return sum_dk(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      const T_partials_return mu_dbl = mu_is_vec ? mu_vec.val(n) : mu_s;
      const T_partials_return kappa_dbl = k_is_vec ? kappa_vec.val(n) : k_s;
      const T_partials_return mukappa_dbl
          = mk_scalar ? mk_s : (mu_dbl * kappa_dbl);
      const T_partials_return kappa_mukappa_dbl
          = mk_scalar ? kmk_s : (kappa_dbl - mukappa_dbl);
      const T_partials_return Pn
          = 1 - inc_beta(mukappa_dbl, kappa_mukappa_dbl, y_dbl);
      ccdf_log += log(Pn);
      if constexpr (!is_constant_all<T_y, T_loc, T_prec>::value) {
        const T_partials_return betafunc_dbl
            = mk_scalar ? betafunc_s : beta(mukappa_dbl, kappa_mukappa_dbl);
        const T_partials_return inv_Pn = inv(Pn);
        if constexpr (!is_constant_all<T_y>::value) {
          const T_partials_return inv_betafunc_dbl
              = mk_scalar ? inv_betafunc_s : inv(betafunc_dbl);
          const T_partials_return dy = -pow(1 - y_dbl, kappa_mukappa_dbl - 1)
                                       * pow(y_dbl, mukappa_dbl - 1) * inv_Pn
                                       * inv_betafunc_dbl;
          if constexpr (y_is_vec) partials<0>(ops_partials)[n] += dy;
          else sum_dy += dy;
        }
        if constexpr (!is_constant_all<T_loc, T_prec>::value) {
          const T_partials_return digamma_mukappa_n
              = mk_scalar ? digamma_mukappa_s : digamma(mukappa_dbl);
          const T_partials_return digamma_kappa_mukappa_n
              = mk_scalar ? digamma_kappa_mukappa_s
                          : digamma(kappa_mukappa_dbl);
          const T_partials_return digamma_kappa_n
              = k_is_vec ? digamma(kappa_dbl) : digamma_kappa_s;
          T_partials_return g1 = 0;
          T_partials_return g2 = 0;
          grad_reg_inc_beta(g1, g2, mukappa_dbl, kappa_mukappa_dbl, y_dbl,
                            digamma_mukappa_n, digamma_kappa_mukappa_n,
                            digamma_kappa_n, betafunc_dbl);
          if constexpr (!is_constant_all<T_loc>::value) {
            const T_partials_return dmu = -kappa_dbl * (g1 - g2) * inv_Pn;
            if constexpr (mu_is_vec) partials<1>(ops_partials)[n] += dmu;
            else sum_dmu += dmu;
          }
          if constexpr (!is_constant_all<T_prec>::value) {
            const T_partials_return dk
                = -(g1 * mu_dbl + g2 * (1 - mu_dbl)) * inv_Pn;
            if constexpr (k_is_vec) partials<2>(ops_partials)[n] += dk;
            else sum_dk += dk;
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_dmu;
    }
    if constexpr (!is_constant_all<T_prec>::value && !k_is_vec) {
      partials<2>(ops_partials)[0] += sum_dk;
    }
    return ops_partials.build(ccdf_log);
  }
#endif

  check_positive(function, "Location parameter", value_of(mu_ref));
  check_less(function, "Location parameter", value_of(mu_ref), 1.0);
  check_positive_finite(function, "Precision parameter", value_of(kappa_ref));
  check_bounded(function, "Random variable", value_of(y_ref), 0.0, 1.0);

  T_partials_return ccdf_log(0.0);
  auto ops_partials = make_partials_propagator(y_ref, mu_ref, kappa_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_kappa_ref> kappa_vec(kappa_ref);
  size_t size_kappa = stan::math::size(kappa);
  size_t size_mu_kappa = max_size(mu, kappa);
  size_t N = max_size(y, mu, kappa);

  VectorBuilder<!is_constant_all<T_loc, T_prec>::value, T_partials_return,
                T_loc, T_prec>
      digamma_mukappa(size_mu_kappa);
  VectorBuilder<!is_constant_all<T_loc, T_prec>::value, T_partials_return,
                T_loc, T_prec>
      digamma_kappa_mukappa(size_mu_kappa);
  VectorBuilder<!is_constant_all<T_loc, T_prec>::value, T_partials_return,
                T_prec>
      digamma_kappa(size_kappa);

  if (!is_constant_all<T_loc, T_prec>::value) {
    for (size_t i = 0; i < size_mu_kappa; i++) {
      const T_partials_return kappa_dbl = kappa_vec.val(i);
      const T_partials_return mukappa_dbl = mu_vec.val(i) * kappa_dbl;
      digamma_mukappa[i] = digamma(mukappa_dbl);
      digamma_kappa_mukappa[i] = digamma(kappa_dbl - mukappa_dbl);
    }

    for (size_t i = 0; i < size_kappa; i++) {
      digamma_kappa[i] = digamma(kappa_vec.val(i));
    }
  }

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return mu_dbl = mu_vec.val(n);
    const T_partials_return kappa_dbl = kappa_vec.val(n);
    const T_partials_return mukappa_dbl = mu_dbl * kappa_dbl;
    const T_partials_return kappa_mukappa_dbl = kappa_dbl - mukappa_dbl;
    const T_partials_return betafunc_dbl = beta(mukappa_dbl, kappa_mukappa_dbl);
    const T_partials_return Pn
        = 1 - inc_beta(mukappa_dbl, kappa_mukappa_dbl, y_dbl);

    ccdf_log += log(Pn);

    const T_partials_return inv_Pn
        = is_constant_all<T_y, T_loc, T_prec>::value ? 0 : inv(Pn);

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] -= pow(1 - y_dbl, kappa_mukappa_dbl - 1)
                                      * pow(y_dbl, mukappa_dbl - 1) * inv_Pn
                                      / betafunc_dbl;
    }

    T_partials_return g1 = 0;
    T_partials_return g2 = 0;

    if (!is_constant_all<T_loc, T_prec>::value) {
      grad_reg_inc_beta(g1, g2, mukappa_dbl, kappa_mukappa_dbl, y_dbl,
                        digamma_mukappa[n], digamma_kappa_mukappa[n],
                        digamma_kappa[n], betafunc_dbl);
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials)[n] -= kappa_dbl * (g1 - g2) * inv_Pn;
    }
    if (!is_constant_all<T_prec>::value) {
      partials<2>(ops_partials)[n]
          -= (g1 * mu_dbl + g2 * (1 - mu_dbl)) * inv_Pn;
    }
  }
  return ops_partials.build(ccdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(kappa)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_proportion_lccdf>(y, mu, kappa)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_proportion_lccdf, false>(
          [](const auto&... nico_a) { return beta_proportion_lccdf(nico_a...); }, y, mu, kappa);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(kappa)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_proportion_lccdf(nico_a...); }(y, mu, kappa));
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
