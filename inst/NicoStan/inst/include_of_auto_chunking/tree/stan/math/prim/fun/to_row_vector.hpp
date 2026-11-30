#ifndef STAN_MATH_PRIM_FUN_TO_ROW_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_TO_ROW_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <type_traits>
#endif
#include <vector>

namespace stan {
namespace math {

// row_vector to_row_vector(matrix)
// row_vector to_row_vector(vector)
// row_vector to_row_vector(row_vector)
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, 1, -1> to_row_vector(
    const EigMat& matrix) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, 1, -1> {
#endif
  using T = value_type_t<EigMat>;
  Eigen::Matrix<T, 1, -1> res(matrix.size());
  Eigen::Map<
      Eigen::Matrix<T, EigMat::RowsAtCompileTime, EigMat::ColsAtCompileTime>>
      res_map(res.data(), matrix.rows(), matrix.cols());
  res_map = matrix;
  return res;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(matrix)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_row_vector>(matrix)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_row_vector, false>(
          [](const auto&... nico_a) { return to_row_vector(nico_a...); }, matrix);
    }
    //// (open rows batch 1: more than min(50, chunk_size) vars, chunk by chunk, functions/to_row_vector.hpp. After the
    ////  engine's own route above: a connected column is re-held as the row there, nothing made
    ////  (vector_transpose_taken); the copy is for what that route does not take)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<decltype(nico_body_of_the_call()), EigMat>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(matrix.size()), matrix)) {
        return ::nico::chunked_functions::copy_by_chunks<decltype(nico_body_of_the_call())>(matrix,
                                                                                            1,
                                                                                            static_cast<long>(matrix.size()));
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(matrix)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_row_vector(nico_a...); }(matrix));
    } else {
      using v_t = value_type_t<EigMat>;
      using d_t = std::decay_t<EigMat>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        const Eigen::Index sz = matrix.size();
        if (sz > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::element_is_the_engines(matrix)) {
          return transpose(to_vector(matrix));
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_row_vector", static_cast<long>(matrix.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// row_vector to_row_vector(real[])
template <typename T>
inline Eigen::Matrix<T, 1, -1> to_row_vector(
    const std::vector<T>& vec) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<T, 1, -1> {
#endif
  return Eigen::Matrix<T, 1, -1>::Map(vec.data(), vec.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(vec)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_row_vector>(vec)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_row_vector, false>(
          [](const auto&... nico_a) { return to_row_vector(nico_a...); }, vec);
    }
    //// (open rows batch 1: more than min(50, chunk_size) vars, chunk by chunk, functions/to_row_vector.hpp. After the
    ////  engine's own route above, which re-holds what it takes with nothing made; the copy is for the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<Eigen::Matrix<T, 1, -1>, std::vector<T>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(vec.size()), vec)) {
        return ::nico::chunked_functions::copy_by_chunks<Eigen::Matrix<T, 1, -1>>(vec,
                                                                                1,
                                                                                static_cast<long>(vec.size()));
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(vec)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_row_vector(nico_a...); }(vec));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        const Eigen::Index sz = static_cast<Eigen::Index>(vec.size());
        if (sz > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(vec)
                || ::nico::auto_chunking::is_a_nuisance_array(vec))) {
          return transpose(to_vector(vec));
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_row_vector", static_cast<long>(vec.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// row_vector to_row_vector(int[])
inline Eigen::Matrix<double, 1, -1> to_row_vector(
    const std::vector<int>& vec) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, 1, -1> {
#endif
  int C = vec.size();
  Eigen::Matrix<double, 1, -1> result(C);
  for (int i = 0; i < C; i++) {
    result(i) = vec[i];
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(vec)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_row_vector>(vec)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_row_vector, false>(
          [](const auto&... nico_a) { return to_row_vector(nico_a...); }, vec);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(vec)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_row_vector(nico_a...); }(vec));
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
