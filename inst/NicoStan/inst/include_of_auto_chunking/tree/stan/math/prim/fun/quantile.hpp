#ifndef STAN_MATH_PRIM_FUN_QUANTILE_HPP
#define STAN_MATH_PRIM_FUN_QUANTILE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <algorithm>
#include <vector>

namespace stan {
namespace math {

/**
 * Return sample quantiles corresponding to the given probabilities.
 * The smallest observation corresponds to a probability of 0 and the largest to
 * a probability of 1.
 *
 * Implements algorithm 7 from Hyndman, R. J. and Fan, Y.,
 * Sample quantiles in Statistical Packages (R's default quantile function)
 *
 * @tparam T An Eigen type with either fixed rows or columns at compile time, or
 * std::vector<double>
 * @param samples_vec Numeric vector whose sample quantiles are wanted
 * @param p Probability with value between 0 and 1.
 * @return Sample quantile.
 * @throw std::invalid_argument If any element of samples_vec is NaN, or size 0.
 * @throw std::domain_error If `p<0` or `p>1`.
 */
template <typename T, require_vector_t<T>* = nullptr,
          require_vector_vt<std::is_arithmetic, T>* = nullptr>
inline double quantile(const T& samples_vec, const double p) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
    //// (cut WB6: stock's body copies the samples; it never runs above min(49, chunk_size) elements outside a chunk)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("quantile", static_cast<long>(samples_vec.size()));
#endif
  check_not_nan("quantile", "p", p);
  check_bounded("quantile", "p", p, 0, 1);

  const size_t n_sample = samples_vec.size();
  if (n_sample == 0) {
    return {};
  }
//// (cut WB6: the loop of our own writing for p of 0 or 1, not Stan's own body (A1); kept, never compiled)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && (n_sample == 1 || p == 0.0 || p == 1.0)) {
    scalar_seq_view<T> x_seq(samples_vec);
    double extreme = static_cast<double>(x_seq[0]);
    check_not_nan("quantile", "samples_vec", extreme);
    for (size_t i = 1; i < n_sample; i++) {
      const double xi = static_cast<double>(x_seq[i]);
      check_not_nan("quantile", "samples_vec", xi);
      if (p == 0.0) {
        if (xi < extreme) extreme = xi;
      } else if (p == 1.0) {
        if (xi > extreme) extreme = xi;
      }
    }
    return extreme;
  }
#endif

  Eigen::Matrix<double, -1, 1> x = as_array_or_scalar(samples_vec);
  check_not_nan("quantile", "samples_vec", x);

  if (n_sample == 1)
    return x.coeff(0);
  else if (p == 0.)
    return *std::min_element(x.data(), x.data() + n_sample);
  else if (p == 1.)
    return *std::max_element(x.data(), x.data() + n_sample);

  double index = (n_sample - 1) * p;
  size_t lo = std::floor(index);
  size_t hi = std::ceil(index);

  std::sort(x.data(), x.data() + n_sample, std::less<double>());

  double h = index - lo;
  return (1 - h) * x.coeff(lo) + h * x.coeff(hi);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(samples_vec), decltype(p)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quantile>(samples_vec, p)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quantile, false>(
          [](const auto&... nico_a) { return quantile(nico_a...); }, samples_vec, p);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(samples_vec), decltype(p)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quantile(nico_a...); }(samples_vec, p));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return sample quantiles corresponding to the given probabilities.
 * The smallest observation corresponds to a probability of 0 and the largest to
 * a probability of 1.
 *
 * Implements algorithm 7 from Hyndman, R. J. and Fan, Y.,
 * Sample quantiles in Statistical Packages (R's default quantile function)
 *
 * @tparam T An Eigen type with either fixed rows or columns at compile time, or
 * std::vector<double>
 * @tparam Tp Type of probabilities vector
 * @param samples_vec Numeric vector whose sample quantiles are wanted
 * @param ps Vector of probability with value between 0 and 1.
 * @return Sample quantiles, one for each p in ps.
 * @throw std::invalid_argument If any of the values are NaN or size 0.
 * @throw std::domain_error If `p<0` or `p>1` for any p in ps.
 */
template <typename T, typename Tp, require_all_vector_t<T, Tp>* = nullptr,
          require_vector_vt<std::is_arithmetic, T>* = nullptr,
          require_std_vector_vt<std::is_arithmetic, Tp>* = nullptr>
inline std::vector<double> quantile(const T& samples_vec, const Tp& ps) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<double> {
    //// (cut WB6: stock's body copies the samples and makes its result of ps.size(); it never runs above min(49,
    ////  chunk_size) elements outside a chunk)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("quantile", std::max(static_cast<long>(samples_vec.size()), static_cast<long>(ps.size())));
#endif
  check_not_nan("quantile", "ps", ps);
  check_bounded("quantile", "ps", ps, 0, 1);

  const size_t n_sample = samples_vec.size();
  const size_t n_ps = ps.size();
  if (n_ps == 0 || n_sample == 0) {
    return {};
  }
//// (cut WB6: the loop of our own writing for ps of 0 or 1, not Stan's own body (A1); kept, never compiled)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()) {
    bool only_ext = (n_sample == 1);
    if (!only_ext) {
      only_ext = true;
      for (size_t k = 0; k < n_ps; k++) {
        const double pk = static_cast<double>(ps[k]);
        if (pk != 0.0 && pk != 1.0) {
          only_ext = false;
          break;
        }
      }
    }
    if (only_ext) {
      scalar_seq_view<T> x_seq(samples_vec);
      double mn = static_cast<double>(x_seq[0]);
      check_not_nan("quantile", "samples_vec", mn);
      double mx = mn;
      for (size_t i = 1; i < n_sample; i++) {
        const double xi = static_cast<double>(x_seq[i]);
        check_not_nan("quantile", "samples_vec", xi);
        if (xi < mn) mn = xi;
        if (xi > mx) mx = xi;
      }
      std::vector<double> out(n_ps);
      for (size_t k = 0; k < n_ps; k++) {
        out[k] = (static_cast<double>(ps[k]) == 1.0) ? mx : mn;
      }
      return out;
    }
  }
#endif

  Eigen::Matrix<double, -1, 1> x = as_array_or_scalar(samples_vec);
  check_not_nan("quantile", "samples_vec", x);

  const auto& p = as_array_or_scalar(ps);
  std::vector<double> ret(n_ps, 0.0);

  std::sort(x.data(), x.data() + n_sample, std::less<double>());
  Eigen::Array<double, -1, 1> index = (n_sample - 1) * p;

  for (size_t i = 0; i < n_ps; ++i) {
    if (p[i] == 0.) {
      ret[i] = x.coeff(0);
    } else if (p[i] == 1.) {
      ret[i] = x.coeff(n_sample - 1);
    } else {
      size_t lo = std::floor(index[i]);
      size_t hi = std::ceil(index[i]);

      double h = index[i] - lo;

      ret[i] = (1 - h) * x.coeff(lo) + h * x.coeff(hi);
    }
  }
  return ret;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(samples_vec), decltype(ps)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quantile>(samples_vec, ps)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quantile, false>(
          [](const auto&... nico_a) { return quantile(nico_a...); }, samples_vec, ps);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(samples_vec), decltype(ps)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quantile(nico_a...); }(samples_vec, ps));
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
