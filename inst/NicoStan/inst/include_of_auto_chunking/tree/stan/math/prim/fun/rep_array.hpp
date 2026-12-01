#ifndef STAN_MATH_PRIM_FUN_REP_ARRAY_HPP
#define STAN_MATH_PRIM_FUN_REP_ARRAY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/rep_matrix.hpp>
#include <stan/math/prim/fun/to_array_2d.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

//// -------------------------------------------------------------------------------------
inline bool rep_array_2d_is_chunked(
    const int m,
    const int n) {

      if (!::nico::auto_chunking::more_than_one_chunk()
          || m <= 0
          || n <= 0) {
            return false;
      }
      const bool cut_m = (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m)))
                         && ::nico::auto_chunking::buffer_can_wait(m)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m));
      const bool cut_n = (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)))
                         && ::nico::auto_chunking::buffer_can_wait(n)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n));
      return cut_m || cut_n;

}

}  // namespace internal
#endif

template <typename T_ret, typename In, require_std_vector_t<T_ret>* = nullptr>
inline std::vector<plain_type_t<In>> rep_array(const In& x, int n) {
  using T = plain_type_t<In>;
  check_nonnegative("rep_array", "n", n);
  return std::vector<T>(n, x);
}
#ifdef NICOSTAN_AUTO_CHUNKING
//// (an array of n integers: filled into storage made once and given by reference, no array made)
template <typename In, std::enable_if_t<std::is_same<In, int>::value>* = nullptr>
inline const std::vector<int>& rep_array(const In& x, int n) {
  check_nonnegative("rep_array", "n", n);
  return ::nico::chunked_var::integers_repeated(x, static_cast<std::size_t>(n));
}
template <typename In, std::enable_if_t<!std::is_same<In, int>::value>* = nullptr>
#else
template <typename In>
#endif
inline std::vector<plain_type_t<In>> rep_array(const In& x, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<plain_type_t<In>> {
    //// (cut RA4, rep_vector.hpp's form: the named stop inside the body, so every path to Stan's body meets it)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_array", static_cast<long>(n));
#endif
  return rep_array<std::vector<plain_type_t<In>>>(x, n);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: only when the engine's
    ////  deferred scalar-repeat kernel (kernel_of_rep_scalar, zero N-sized buffers) does not take the call below)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, In>::value) {
      if (!::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array>(x, n)
          && ::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(n))) {
        check_nonnegative("rep_array", "n", n);
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(n), 1L,
                                                    ::nico::chunked_functions::index_of_the_one_element{});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array>(x, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array, false>(
          [](const auto&... nico_a) { return rep_array(nico_a...); }, x, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rep_array(nico_a...); }(x, n));
    } else {
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_array", static_cast<long>(n));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<In>, stan::math::var_value<double>>::value) {
      if (::nico::auto_chunking::more_than_one_chunk() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))
          && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(n))
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        using v_t = std::decay_t<In>;
        Eigen::Matrix<v_t, -1, 1> tmp;
        if (::nico::auto_chunking::hold_a_constant_vector(tmp, x, static_cast<Eigen::Index>(n))) {
          return to_array_1d(tmp);
        }
      }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename In>
inline std::vector<std::vector<plain_type_t<In>>> rep_array(const In& x, int m,
                                                            int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<std::vector<plain_type_t<In>>> {
    //// (cut RA4, rep_vector.hpp's form: the named stop inside the body, so every path to Stan's body meets it)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_array", static_cast<long>(m) * static_cast<long>(n));
#endif
  using std::vector;
  using T = plain_type_t<In>;
  check_nonnegative("rep_array", "rows", m);
  check_nonnegative("rep_array", "cols", n);
  return vector<vector<T>>(m, vector<T>(n, x));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array>(x, m, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array, false>(
          [](const auto&... nico_a) { return rep_array(nico_a...); }, x, m, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rep_array(nico_a...); }(x, m, n));
    } else {
      if constexpr (std::is_same<
                        typename std::decay<In>::type,
                        stan::math::var_value<double>>::value) {
            if (stan::math::internal::rep_array_2d_is_chunked(
                    m,
                    n)) {
                  return stan::math::to_array_2d(
                      stan::math::rep_matrix(
                          x,
                          m,
                          n));
            }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_array", static_cast<long>(m) * static_cast<long>(n));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<
                      typename std::decay<In>::type,
                      stan::math::var_value<double>>::value) {
          if (stan::math::internal::rep_array_2d_is_chunked(
                  m,
                  n)) {
                return stan::math::to_array_2d(
                    stan::math::rep_matrix(
                        x,
                        m,
                        n));
          }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename In>
inline std::vector<std::vector<std::vector<plain_type_t<In>>>> rep_array(
    const In& x, int k, int m, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<std::vector<std::vector<plain_type_t<In>>>> {
    //// (cut RA4, rep_vector.hpp's form: the named stop inside the body, so every path to Stan's body meets it)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_array", static_cast<long>(k) * static_cast<long>(m) * static_cast<long>(n));
#endif
  using std::vector;
  using T = plain_type_t<In>;
  check_nonnegative("rep_array", "shelfs", k);
  check_nonnegative("rep_array", "rows", m);
  check_nonnegative("rep_array", "cols", n);
  return vector<vector<vector<T>>>(k, vector<vector<T>>(m, vector<T>(n, x)));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(k), decltype(m), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array>(x, k, m, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_array, false>(
          [](const auto&... nico_a) { return rep_array(nico_a...); }, x, k, m, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(k), decltype(m), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rep_array(nico_a...); }(x, k, m, n));
    } else {
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "rep_array", static_cast<long>(k) * static_cast<long>(m) * static_cast<long>(n));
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
