#ifndef STAN_MATH_PRIM_FUN_SORT_DESC_HPP
#define STAN_MATH_PRIM_FUN_SORT_DESC_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/atan.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/sort_indices_desc.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <cmath>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#endif
#include <algorithm>
#include <functional>
#include <vector>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename VecT>
inline Eigen::Matrix<stan::value_type_t<VecT>, -1, 1> sort_desc_pack_by_indices(
    const VecT& v,
    const std::vector<int>& idx) {

      const Eigen::Index n = v.size();
      const Eigen::Index s_len = std::max<Eigen::Index>(
          65,
          n);
      const Eigen::Matrix<stan::value_type_t<VecT>, -1, 1> z_seed
          = stan::math::rep_vector(
                stan::value_type_t<VecT>(0.0),
                static_cast<int>(s_len));
      if (!reinterpret_cast<
              const Eigen::DenseStorage<stan::value_type_t<VecT>, -1, -1, 1, 0>&>(
              z_seed).nico_holds_an_operation()) {
            return Eigen::Matrix<stan::value_type_t<VecT>, -1, 1>();
      }
      Eigen::Matrix<stan::value_type_t<VecT>, -1, 1> acc = z_seed;
      //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
      for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < n; pos += nico_piece) {
            const Eigen::Index blk = (n - pos < nico_piece) ? (n - pos) : nico_piece;
            Eigen::Map<Eigen::Matrix<stan::value_type_t<VecT>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
            for (Eigen::Index q = 0; q < blk; q++) {
                  tile.coeffRef(q) = v.coeff(
                      static_cast<Eigen::Index>(
                          idx[static_cast<std::size_t>(pos + q)] - 1));
            }
            acc = stan::math::append_row(
                      acc,
                      tile);
      }
      return stan::math::tail(
          acc,
          static_cast<int>(n));
}

template <typename VecT>
inline bool sort_desc_unheld_has_nan(const VecT& v) {

      const Eigen::Index n = v.size();
      for (Eigen::Index k = 0; k < n; k++) {
            if (std::isnan(v.coeff(k).val())) {
                  return true;
            }
      }
      return false;
}

template <typename VecT>
inline bool sort_desc_held_has_nan(const VecT& v) {

      const stan::math::var_value<double> sum_val = stan::math::sum(v);
      if (!std::isnan(sum_val.val())) {
            return false;
      }
      const stan::math::var_value<double> atan_sum = stan::math::sum(stan::math::atan(v));
      return std::isnan(atan_sum.val());
}

}  // namespace internal
#endif

/**
 * Return the specified standard vector in descending order.
 *
 * @tparam T Type of elements contained in vector.
 * @param xs Vector to order.
 * @return Vector in descending order.
 * @throw std::domain_error If any of the values are NaN.
 */
template <typename T>
inline std::vector<T> sort_desc(std::vector<T> xs) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<T> {
#endif
  check_not_nan("sort_asc", "container argument", xs);
  std::sort(xs.begin(), xs.end(), std::greater<T>());
  return xs;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(xs)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
      if (!::nico::auto_chunking::is_a_held_op_array(xs)
          && !::nico::auto_chunking::is_a_nuisance_array(xs)) {
        stan::math::check_not_nan(
            "sort_asc",
            "container argument",
            xs);
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sort_desc>(xs)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sort_desc, false>(
          [](const auto&... nico_a) { return sort_desc(nico_a...); }, xs);
    }
    //// (open rows batch 1: min(49, chunk_size) elements or more, chunk by chunk, functions/sort_desc.hpp. After the
    ////  engine's own route above, which takes a held array; the copy is for the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<std::vector<T>, std::vector<T>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(xs.size()), xs)) {
        return ::nico::chunked_functions::sort_by_chunks<false, std::vector<T>>(xs);
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(xs)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sort_desc(nico_a...); }(xs));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        if (xs.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(xs)
                || ::nico::auto_chunking::is_a_nuisance_array(xs))) {
          Eigen::Matrix<std::decay_t<T>, -1, 1> v = stan::math::to_vector(xs);
          if (internal::sort_desc_held_has_nan(v)) {
            stan::math::check_not_nan(
                "sort_asc",
                "container argument",
                std::numeric_limits<double>::quiet_NaN());
          }
          return stan::math::to_array_1d(
              ::nico::auto_chunking::gather_by_an_index(
                  v,
                  stan::math::sort_indices_desc(v)));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(xs)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sort_desc", ::nico::chunked_functions::elements_of_an_operand(xs));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the specified vector in descending order.
 *
 * @tparam EigVec type of the vector
 *
 * @param xs Vector to order.
 * @return Vector in descending order.
 * @throw std::domain_error If any of the values are NaN.
 */
template <typename EigVec, require_eigen_vector_t<EigVec>* = nullptr>
inline plain_type_t<EigVec> sort_desc(EigVec&& xs) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> plain_type_t<EigVec> {
#endif
  plain_type_t<EigVec> x = std::forward<EigVec>(xs);
  check_not_nan("sort_asc", "container argument", x);
  std::sort(x.data(), x.data() + x.size(),
            std::greater<value_type_t<EigVec>>());
  return x;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(xs)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if constexpr (std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::value_type_t<EigVec>, -1, 1>>::value) {
      const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, -1, 1, 0>& xs_st_pre
          = reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, -1, 1, 0>&>(
                xs);
      if (!xs_st_pre.nico_holds_an_operation()
          && !xs_st_pre.nico_is_a_nuisance()
          && !xs_st_pre.nico_waits()
          && internal::sort_desc_unheld_has_nan(xs)) {
        stan::math::check_not_nan(
            "sort_asc",
            "container argument",
            std::numeric_limits<double>::quiet_NaN());
      }
    } else if constexpr (std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::value_type_t<EigVec>, 1, -1>>::value) {
      const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, 1, -1, 0>& xs_st_pre
          = reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, 1, -1, 0>&>(
                xs);
      if (!xs_st_pre.nico_holds_an_operation()
          && !xs_st_pre.nico_is_a_nuisance_row()
          && !xs_st_pre.nico_waits()
          && internal::sort_desc_unheld_has_nan(xs)) {
        stan::math::check_not_nan(
            "sort_asc",
            "container argument",
            std::numeric_limits<double>::quiet_NaN());
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sort_desc>(xs)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sort_desc, false>(
          [](const auto&... nico_a) { return sort_desc(nico_a...); }, xs);
    }
    //// (open rows batch 1: min(49, chunk_size) elements or more, chunk by chunk, functions/sort_desc.hpp. After the
    ////  engine's own route above, which takes a held vector; the copy is for the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<plain_type_t<EigVec>, std::decay_t<EigVec>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(xs.size()), xs)) {
        return ::nico::chunked_functions::sort_by_chunks<false, plain_type_t<EigVec>>(xs);
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(xs)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sort_desc(nico_a...); }(xs));
    } else {
      if constexpr (std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::value_type_t<EigVec>, -1, 1>>::value) {
        const bool xs_held
            = reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, -1, 1, 0>&>(
                  xs).nico_holds_an_operation();
        if (xs.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()) {
          if (xs_held) {
            if (internal::sort_desc_held_has_nan(xs)) {
              stan::math::check_not_nan(
                  "sort_asc",
                  "container argument",
                  std::numeric_limits<double>::quiet_NaN());
            }
            return ::nico::auto_chunking::gather_by_an_index(
                xs,
                stan::math::sort_indices_desc(xs));
          } else if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(xs.size()))
                     && ::nico::auto_chunking::buffer_can_wait(xs.size())
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(xs.size()))) {
            if (!internal::sort_desc_unheld_has_nan(xs)) {
              const Eigen::Matrix<stan::value_type_t<EigVec>, -1, 1> packed
                  = internal::sort_desc_pack_by_indices(
                        xs,
                        stan::math::sort_indices_desc(xs));
              if (reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, -1, 1, 0>&>(
                      packed).nico_holds_an_operation()) {
                return packed;
              }
            }
          }
        }
      } else if constexpr (std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::value_type_t<EigVec>, 1, -1>>::value) {
        const bool xs_held
            = reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, 1, -1, 0>&>(
                  xs).nico_holds_an_operation();
        if (xs.size() > 0
            && ::nico::auto_chunking::more_than_one_chunk()
            && (xs_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(xs.size()))
                    && ::nico::auto_chunking::buffer_can_wait(xs.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(xs.size()))))) {
          const Eigen::Matrix<stan::value_type_t<EigVec>, -1, 1> v = stan::math::to_vector(xs);
          const bool v_held
              = reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, -1, 1, 0>&>(
                    v).nico_holds_an_operation();
          if (v_held) {
            if (internal::sort_desc_held_has_nan(v)) {
              stan::math::check_not_nan(
                  "sort_asc",
                  "container argument",
                  std::numeric_limits<double>::quiet_NaN());
            }
            return stan::math::transpose(
                ::nico::auto_chunking::gather_by_an_index(
                    v,
                    stan::math::sort_indices_desc(v)));
          } else if (!internal::sort_desc_unheld_has_nan(v)) {
            const Eigen::Matrix<stan::value_type_t<EigVec>, -1, 1> packed
                = internal::sort_desc_pack_by_indices(
                      v,
                      stan::math::sort_indices_desc(v));
            if (reinterpret_cast<const Eigen::DenseStorage<stan::value_type_t<EigVec>, -1, -1, 1, 0>&>(
                    packed).nico_holds_an_operation()) {
              return stan::math::transpose(packed);
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(xs)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sort_desc", ::nico::chunked_functions::elements_of_an_operand(xs));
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
