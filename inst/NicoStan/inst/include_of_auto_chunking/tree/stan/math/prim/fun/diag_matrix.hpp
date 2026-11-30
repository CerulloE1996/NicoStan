#ifndef STAN_MATH_PRIM_FUN_DIAG_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_DIAG_MATRIX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/diag_matrix_declared.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return a square diagonal matrix with the specified vector of
 * coefficients as the diagonal values.
 *
 * @tparam EigVec type of the vector (must be derived from \c Eigen::MatrixBase
 * and have one compile time dimmension equal to 1)
 * @param[in] v Specified vector.
 * @return Diagonal matrix with vector as diagonal values.
 */
template <typename EigVec, require_eigen_vector_t<EigVec>* = nullptr>
inline Eigen::Matrix<value_type_t<EigVec>, -1, -1>
diag_matrix(const EigVec& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars whose k x k result is bigger than min(50, chunk_size): Stan's own v.asDiagonal() chunk by
  ////  chunk over the result's elements, functions/diag_matrix.hpp; agent 032, 25 Nov)
  if constexpr (std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()) * static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::diag_matrix_by_chunks<
          Eigen::Matrix<stan::math::var_value<double>, -1, -1>>(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigVec>, -1, -1> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    //// (its body makes the K x K result, so the count is the result's, the checker's 08:3x point)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("diag_matrix", static_cast<long>(v.size()) * static_cast<long>(v.size()));
#endif
  return v.asDiagonal();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_matrix>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_matrix, false>(
          [](const auto&... nico_a) { return diag_matrix(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return diag_matrix(nico_a...); }(v));
    } else {
      using v_t = value_type_t<EigVec>;
      using dv_t = std::decay_t<EigVec>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using rv_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<dv_t, vec_t>::value || std::is_same<dv_t, rv_t>::value)) {
        const Eigen::Index k = v.size();
        if (::nico::auto_chunking::more_than_one_chunk() && k > 0) {
          bool is_held = false;
          if constexpr (std::is_same<dv_t, vec_t>::value) {
            is_held = reinterpret_cast<const col_st_t&>(v).nico_holds_an_operation();
          } else {
            is_held = reinterpret_cast<const rv_st_t&>(v).nico_holds_an_operation();
          }
          const bool cut_k = (::nico::auto_chunking::buffer_can_wait(k)
                              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(k)));
          if (!cut_k && k <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(k * k))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> out
                = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                          k,
                          k);
                  });
            if (is_held) {
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> v_col;
              if constexpr (std::is_same<typename std::decay<EigVec>::type, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                v_col = stan::math::to_vector(v);
              }
              const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& src_vec
                  = std::is_same<typename std::decay<EigVec>::type, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                  ? reinterpret_cast<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>&>(v)
                  : v_col;
              const bool src_held
                  = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(src_vec).nico_holds_an_operation();
              for (Eigen::Index j = 0; j < k; j++) {
                const stan::math::var_value<double> diag_val
                    = src_held
                    ? ::nico::auto_chunking::element_of_a_held_vector(
                        src_vec,
                        j)
                    : src_vec.coeff(j);
                for (Eigen::Index i = 0; i < k; i++) {
                  out.coeffRef(
                      i,
                      j)
                      = (i == j) ? diag_val : stan::math::var_value<double>(0.0);
                }
              }
            } else {
              for (Eigen::Index j = 0; j < k; j++) {
                for (Eigen::Index i = 0; i < k; i++) {
                  out.coeffRef(
                      i,
                      j)
                      = (i == j) ? v.coeff(i) : stan::math::var_value<double>(0.0);
                }
              }
            }
            return out;
          }
          if (cut_k && (is_held || ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(k)))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> v_col;
            if (is_held) {
              if constexpr (std::is_same<typename std::decay<EigVec>::type, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                v_col = stan::math::to_vector(v);
              }
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_full
                = stan::math::rep_vector(
                    stan::math::var_value<double>(0.0),
                    static_cast<int>(k));
            if (reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(z_full).nico_holds_an_operation()) {
              const Eigen::Matrix<stan::math::var_value<double>, -1, 1> w_e
                  = stan::math::append_row(
                      stan::math::append_row(
                          z_full,
                          stan::math::var_value<double>(1.0)),
                      z_full);
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
              Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& out_st
                  = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(out);
              bool out_init = false;
              bool ok = true;
              for (Eigen::Index j = 0; j < k; j++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ej
                    = stan::math::segment(
                        w_e,
                        static_cast<std::size_t>(k - j + 1),
                        static_cast<std::size_t>(k));
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
                if (is_held) {
                  if constexpr (std::is_same<typename std::decay<EigVec>::type, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                    cj = stan::math::elt_multiply(
                        v,
                        ej);
                  } else {
                    cj = stan::math::elt_multiply(
                        v_col,
                        ej);
                  }
                } else {
                  cj = stan::math::multiply(
                      ej,
                      v.coeff(j));
                }
                if (!reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_holds_an_operation()) {
                  ok = false;
                  break;
                }
                if (!out_init) {
                  out_st.nico_wait(
                      k,
                      k);
                  out_init = true;
                }
                const std::uintptr_t h
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_column(
                    j,
                    h);
              }
              if (ok && out_init) {
                return out;
              }
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body, a k x k result of k * k elements, never runs above
      ////  min(50, chunk_size) elements during an evaluation; recipe of the one worker, the wiring; agent 032, 25 Nov)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "diag_matrix", static_cast<long>(v.size()) * static_cast<long>(v.size()));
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
