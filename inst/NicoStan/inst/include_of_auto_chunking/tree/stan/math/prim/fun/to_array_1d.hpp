#ifndef STAN_MATH_PRIM_FUN_TO_ARRAY_1D_HPP
#define STAN_MATH_PRIM_FUN_TO_ARRAY_1D_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_vector.hpp>
#include <type_traits>
#endif
#include <vector>

namespace stan {
namespace math {

// real[] to_array_1d(matrix)
// real[] to_array_1d(row_vector)
// real[] to_array_1d(vector)
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline std::vector<value_type_t<EigMat>> to_array_1d(const EigMat& matrix) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<value_type_t<EigMat>> {
#endif
  using T_val = value_type_t<EigMat>;
  std::vector<T_val> result(matrix.size());
  Eigen::Map<Eigen::Matrix<T_val, EigMat::RowsAtCompileTime,
                           EigMat::ColsAtCompileTime>>(
      result.data(), matrix.rows(), matrix.cols())
      = matrix;
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(matrix)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_array_1d>(matrix)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_array_1d, false>(
          [](const auto&... nico_a) { return to_array_1d(nico_a...); }, matrix);
    }
    //// (open rows batch 1: more than min(50, chunk_size) vars, chunk by chunk, functions/to_array_1d.hpp. After the
    ////  engine's own route above, which re-holds what it takes; the copy is for the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<std::vector<value_type_t<EigMat>>, EigMat>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(matrix.size()), matrix)) {
        return ::nico::chunked_functions::copy_by_chunks<std::vector<value_type_t<EigMat>>>(matrix,
                                                                                           static_cast<long>(matrix.size()),
                                                                                           1);
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(matrix)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_array_1d(nico_a...); }(matrix));
    } else {
      if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    || std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        bool m_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
          m_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<EigMat>, -1, 1, -1, 0>&>(matrix).nico_holds_an_operation();
        } else {
          const auto& st = reinterpret_cast<const Eigen::DenseStorage<value_type_t<EigMat>, -1, -1, -1, 0>&>(matrix);
          m_held = st.nico_in_columns() || st.nico_in_rows();
        }
        if (matrix.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (m_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(matrix.size())) && ::nico::auto_chunking::buffer_can_wait(matrix.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(matrix.size()))))) {
          return to_array_1d(to_vector(matrix));
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_1d", static_cast<long>(matrix.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// real[] to_array_1d(...)
template <typename T>
inline std::vector<T> to_array_1d(const std::vector<T>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<T> {
#endif
  return x;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_array_1d>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_array_1d, false>(
          [](const auto&... nico_a) { return to_array_1d(nico_a...); }, x);
    }
    //// (open rows batch 1: more than min(50, chunk_size) vars, chunk by chunk, functions/to_array_1d.hpp. After the
    ////  engine's own route above, which re-holds what it takes; the copy is for the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<std::vector<T>, std::vector<T>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(x.size()), x)) {
        return ::nico::chunked_functions::copy_by_chunks<std::vector<T>>(x, static_cast<long>(x.size()), 1);
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_array_1d(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(to_vector(x));
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_1d", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// real[] to_array_1d(...)
template <typename T>
inline std::vector<typename scalar_type<T>::type> to_array_1d(
    const std::vector<std::vector<T>>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  {
    if constexpr (std::is_same<T, stan::math::var_value<double>>::value) {
      using v_t = T;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const size_t size1 = x.size();
      if (size1 > 0 && ::nico::auto_chunking::more_than_one_chunk()) {
        const size_t size2 = x[0].size();
        if (size2 > 0
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(size2))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(size2))) {
          bool all_ready = true;
          for (size_t i = 0; i < size1; i++) {
            if (x[i].size() != size2
                || (!::nico::auto_chunking::is_a_held_op_array(x[i])
                    && !::nico::auto_chunking::is_a_nuisance_array(x[i]))) {
              all_ready = false;
              break;
            }
          }
          if (all_ready) {
            //// (one matrix of size2 rows and size1 columns, column i held by the operation of x[i], then Stan's own
            ////  to_array_1d of it, column by column, as the flatten of a matrix held in columns; x[i][j] lands at
            ////  i * size2 + j, stock's order; no pieces joined by append_row)
            using mat_t = Eigen::Matrix<v_t, -1, -1>;
            using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            bool all_held = true;
            for (std::size_t i = 0; i < size1; i++) {
              vec_t column_i = stan::math::to_vector(x[i]);
              if (!reinterpret_cast<const col_st_t&>(column_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (i == 0) {
                out_st.nico_wait(static_cast<Eigen::Index>(size2), static_cast<Eigen::Index>(size1));
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(column_i).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(static_cast<Eigen::Index>(i), h);
            }
            if (all_held) {
              return stan::math::to_array_1d(out);
            }
          }
        }
      }
    }
  }
  auto nico_body_of_the_call = [&]() -> std::vector<typename scalar_type<T>::type> {
#endif
  size_t size1 = x.size();
  size_t size2 = 0;
  if (size1 != 0) {
    size2 = x[0].size();
  }
  std::vector<T> y(size1 * size2);
  for (size_t i = 0, ij = 0; i < size1; i++) {
    for (size_t j = 0; j < size2; j++, ij++) {
      y[ij] = x[i][j];
    }
  }
  return to_array_1d(y);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_array_1d>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_array_1d, false>(
          [](const auto&... nico_a) { return to_array_1d(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_array_1d(nico_a...); }(x));
    } else {
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more; the elements are the rows' sizes summed)
      long nico_elements = 0;
      for (const auto& nico_row : x) nico_elements += static_cast<long>(nico_row.size());
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_1d", nico_elements);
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
