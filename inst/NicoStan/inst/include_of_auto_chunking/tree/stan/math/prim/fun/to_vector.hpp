#ifndef STAN_MATH_PRIM_FUN_TO_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_TO_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>

namespace stan {
namespace math {

// vector to_vector(matrix)
// vector to_vector(row_vector)
// vector to_vector(vector)
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, -1, 1> to_vector(
    const EigMat& matrix) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::every_call_is_a_var<value_type_t<EigMat>>::value) {
    if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<value_type_t<EigMat>, -1, 1>>::value
                  || std::is_same<std::decay_t<EigMat>, Eigen::Matrix<value_type_t<EigMat>, 1, -1>>::value
                  || std::is_same<std::decay_t<EigMat>, Eigen::Matrix<value_type_t<EigMat>, -1, -1>>::value) {
      const std::uintptr_t nico_bits = *reinterpret_cast<const std::uintptr_t*>(&matrix);
      if ((nico_bits & 5) == 0 && (nico_bits & 7) != 6 && nico_bits != 0 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(matrix.size()))) {
        Eigen::Matrix<stan::value_type_t<EigMat>, -1, 1> res(matrix.size());
        const stan::value_type_t<EigMat>* src = reinterpret_cast<const stan::value_type_t<EigMat>*>(
            nico_bits & ~static_cast<std::uintptr_t>(6));
        for (Eigen::Index k = 0; k < matrix.size(); k++) {
          res.coeffRef(k) = src[k];
        }
        return res;
      }
    }
    Eigen::Matrix<value_type_t<EigMat>, -1, 1> held;
    if (::nico::auto_chunking::vector_from_held_columns(held, matrix)) return held;
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, 1> {
#endif
  using T = value_type_t<EigMat>;
  Eigen::Matrix<T, -1, 1> res(matrix.size());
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
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector>(matrix)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector, false>(
          [](const auto&... nico_a) { return to_vector(nico_a...); }, matrix);
    }
    //// (open rows batch 1: more than min(50, chunk_size) elements of vars, chunk by chunk, functions/to_vector.hpp;
    ////  element k is the matrix's element k in column-major order. After the engine's own route above: a connected
    ////  vector (a held row, a result another function holds over its stores) is re-held there, nothing made
    ////  (vector_transpose_taken); the copy is for the vectors that route does not take)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<decltype(nico_body_of_the_call()), EigMat>::value
                  && is_var<value_type_t<EigMat>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(matrix.size()), matrix)) {
        return ::nico::chunked_functions::copy_by_chunks<decltype(nico_body_of_the_call())>(matrix,
                                                                                            static_cast<long>(matrix.size()),
                                                                                            1);
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(matrix)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_vector(nico_a...); }(matrix));
    } else {
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_vector", static_cast<long>(matrix.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// vector to_vector(real[])
template <typename T>
inline Eigen::Matrix<T, -1, 1> to_vector(
    const std::vector<T>& vec) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<T, -1, 1> {
#endif
  return Eigen::Matrix<T, -1, 1>::Map(vec.data(), vec.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(vec)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector>(vec)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector, false>(
          [](const auto&... nico_a) { return to_vector(nico_a...); }, vec);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(vec)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_vector(nico_a...); }(vec));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        if (vec.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()) {
          if (::nico::auto_chunking::is_a_held_op_array(vec)) {
            const std::uintptr_t first_word = *reinterpret_cast<const std::uintptr_t*>(&vec);
            const std::uintptr_t h = first_word >> 3;
            if ((first_word & 7) == 1 && h > 0) {
              ::nico::auto_chunking::operation_is_shared(h);
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> out;
              reinterpret_cast<
                  Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out)
                  .nico_hold(
                      h,
                      static_cast<Eigen::Index>(vec.size()));
              return out;
            }
          }
          if (::nico::auto_chunking::is_a_nuisance_array(vec)) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> out;
            reinterpret_cast<
                Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out)
                .nico_hold_nuisance(
                    ::nico::auto_chunking::nuisance_position_of_array(vec),
                    static_cast<Eigen::Index>(vec.size()));
            return out;
          }
        }
        //// (open rows batch 1, 25 Nov: a plain array of more than min(50, chunk_size) vars, chunk by chunk,
        ////  functions/to_vector.hpp, after the two handles above, which make nothing)
        if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(vec.size()), vec)) {
          return ::nico::chunked_functions::copy_by_chunks<Eigen::Matrix<T, -1, 1>>(
              vec, static_cast<long>(vec.size()), 1);
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_vector", static_cast<long>(vec.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

// vector to_vector(int[])
inline Eigen::Matrix<double, -1, 1> to_vector(
    const std::vector<int>& vec) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, 1> {
#endif
  int R = vec.size();
  Eigen::Matrix<double, -1, 1> result(R);
  for (int i = 0; i < R; i++) {
    result(i) = vec[i];
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(vec)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector>(vec)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector, false>(
          [](const auto&... nico_a) { return to_vector(nico_a...); }, vec);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(vec)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_vector(nico_a...); }(vec));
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
