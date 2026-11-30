#ifndef STAN_MATH_PRIM_FUN_APPEND_ARRAY_HPP
#define STAN_MATH_PRIM_FUN_APPEND_ARRAY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/append_array_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/dims.hpp>
#include <stan/math/prim/fun/resize.hpp>
#include <stan/math/prim/fun/assign.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <type_traits>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Return the concatenation of two specified vectors in the order of
 *   the arguments.
 *
 * The return type is computed with append_return_type
 *
 * @tparam T1 type of elements in first vector
 * @tparam T2 type of elements in second vector
 * @param x First vector
 * @param y Second vector
 * @return A vector of x and y concatenated together (in that order)
 */
template <typename T1, typename T2>
inline typename append_return_type<std::vector<T1>, std::vector<T2> >::type
append_array(const std::vector<T1>& x, const std::vector<T2>& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (W-ROUTES 26 Nov: two std::vectors of numbers or vars, at least one of vars, of min(50, chunk_size) or more
  ////  elements together, each read by chunks: Stan's own append_array through the one gather route,
  ////  NicoStan/auto_chunking_in_var/functions/append_array_by_chunks.hpp)
  if constexpr (std::is_same<typename append_return_type<std::vector<T1>, std::vector<T2> >::type,
                             std::vector<var_value<double>>>::value) {
    if (::nico::chunked_functions::append_array_runs_by_chunks(x, y)) {
      typename append_return_type<std::vector<T1>, std::vector<T2> >::type nico_result;
      ::nico::chunked_functions::append_array_by_chunks(nico_result, x, y);
      return nico_result;
    }
  }
  auto nico_body_of_the_call = [&]() -> typename append_return_type<std::vector<T1>, std::vector<T2> >::type {
  //// (W-ROUTES 26 Nov, #3's QC 03:1x: no chunked route took a call with vars: Stan's own whole body never runs above
  ////  min(50, chunk_size) elements)
  if constexpr (is_var<value_type_t<typename append_return_type<std::vector<T1>, std::vector<T2> >::type>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("append_array", static_cast<long>(x.size() + y.size()));
  }
#endif
  typename append_return_type<std::vector<T1>, std::vector<T2> >::type z;
  std::vector<int> zdims;
  if (x.empty()) {
    zdims = dims(y);
    zdims[0] += x.size();
  } else {
    zdims = dims(x);
    zdims[0] += y.size();
  }
  resize(z, zdims);
  for (size_t i = 0; i < x.size(); ++i) {
    assign(z[i], x[i]);
  }
  for (size_t i = 0; i < y.size(); ++i) {
    assign(z[i + x.size()], y[i]);
  }
  return z;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_array>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_array, false>(
          [](const auto&... nico_a) { return append_array(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_array(nico_a...); }(x, y));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, std::vector<stan::math::var_value<double>>>::value) {
        using v_t = value_type_t<nico_plain_of_the_call>;
        const Eigen::Index total = static_cast<Eigen::Index>(x.size() + y.size());
        bool any_held_pre = false;
        if constexpr (std::is_same<T1, v_t>::value) {
          any_held_pre = any_held_pre || ::nico::auto_chunking::is_a_held_op_array(x)
                         || ::nico::auto_chunking::is_a_nuisance_array(x);
        }
        if constexpr (std::is_same<T2, v_t>::value) {
          any_held_pre = any_held_pre || ::nico::auto_chunking::is_a_held_op_array(y)
                         || ::nico::auto_chunking::is_a_nuisance_array(y);
        }
        if (total > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (any_held_pre
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(total)) && ::nico::auto_chunking::buffer_can_wait(total)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(total))))) {
          bool any_held = false;
          if constexpr (std::is_same<T1, v_t>::value) {
            any_held = any_held || ::nico::auto_chunking::is_a_held_op_array(x)
                       || ::nico::auto_chunking::is_a_nuisance_array(x);
          }
          if constexpr (std::is_same<T2, v_t>::value) {
            any_held = any_held || ::nico::auto_chunking::is_a_held_op_array(y)
                       || ::nico::auto_chunking::is_a_nuisance_array(y);
          }
          if (any_held) {
            if (x.empty()) {
              if constexpr (std::is_same<T2, v_t>::value) {
                return to_array_1d(to_vector(y));
              }
            } else if (y.empty()) {
              if constexpr (std::is_same<T1, v_t>::value) {
                return to_array_1d(to_vector(x));
              }
            } else {
              return to_array_1d(append_row(to_vector(x), to_vector(y)));
            }
          }
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the concatenation of two specified vectors in the order of
 *   the arguments.
 *
 * @tparam T1 type of elements in both vectors
 * @param x First vector
 * @param y Second vector
 * @return A vector of x and y concatenated together (in that order)
 */
template <typename T1>
inline std::vector<T1> append_array(const std::vector<T1>& x,
                                    const std::vector<T1>& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (W-ROUTES 26 Nov: two std::vectors of vars, of min(50, chunk_size) or more elements together, each read by
  ////  chunks: Stan's own append_array through the one gather route, functions/append_array_by_chunks.hpp; the
  ////  result is the engine's held array over the store of the evaluation, its handle the caller's)
  if constexpr (std::is_same<T1, var_value<double>>::value) {
    if (::nico::chunked_functions::append_array_runs_by_chunks(x, y)) {
      std::decay_t<decltype(x)> nico_result;
      ::nico::chunked_functions::append_array_by_chunks(nico_result, x, y);
      return nico_result;
    }
  }
  auto nico_body_of_the_call = [&]() -> std::vector<T1> {
  //// (W-ROUTES 26 Nov, #3's QC 03:1x: no chunked route took a call with vars: Stan's own whole body never runs above
  ////  min(50, chunk_size) elements)
  if constexpr (is_var<T1>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("append_array", static_cast<long>(x.size() + y.size()));
  }
#endif
  std::vector<T1> z;

  if (!x.empty() && !y.empty()) {
    std::vector<int> xdims = dims(x), ydims = dims(y);
    check_matching_sizes("append_array", "dimension of x", xdims,
                         "dimension of y", ydims);
    for (size_t i = 1; i < xdims.size(); ++i) {
      check_size_match("append_array", "shape of x", xdims[i], "shape of y",
                       ydims[i]);
    }
  }

  z.reserve(x.size() + y.size());
  z.insert(z.end(), x.begin(), x.end());
  z.insert(z.end(), y.begin(), y.end());
  return z;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_array>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_array, false>(
          [](const auto&... nico_a) { return append_array(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_array(nico_a...); }(x, y));
    } else {
      if constexpr (std::is_same<T1, stan::math::var_value<double>>::value) {
        using v_t = T1;
        const Eigen::Index total = static_cast<Eigen::Index>(x.size() + y.size());
        if (total > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x)
                || ::nico::auto_chunking::is_a_held_op_array(y)
                || ::nico::auto_chunking::is_a_nuisance_array(y))) {
          if (x.empty()) {
            return to_array_1d(to_vector(y));
          } else if (y.empty()) {
            return to_array_1d(to_vector(x));
          } else {
            return to_array_1d(append_row(to_vector(x), to_vector(y)));
          }
        }
      }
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
