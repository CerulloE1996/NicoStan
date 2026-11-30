#ifndef STAN_MATH_PRIM_FUN_TO_ARRAY_2D_HPP
#define STAN_MATH_PRIM_FUN_TO_ARRAY_2D_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_one_worker_agent_087.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_array_2d_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#endif

namespace stan {
namespace math {

// real[, ] to_array_2d(matrix)
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline std::vector<std::vector<value_type_t<EigMat>>> to_array_2d(
    const EigMat& matrix) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call
      = [&]() -> std::vector<std::vector<value_type_t<EigMat>>> {
#endif
  using std::vector;
  using T = value_type_t<EigMat>;
  const Eigen::Ref<const Eigen::Matrix<T, EigMat::RowsAtCompileTime,
                                       EigMat::ColsAtCompileTime>>& mat_ref
      = matrix;
  int C = matrix.cols();
  int R = matrix.rows();
  vector<vector<T>> result(R, vector<T>(C));
  for (int i = 0, ij = 0; i < C; i++) {
    for (int j = 0; j < R; j++, ij++) {
      result[j][i] = mat_ref.data()[ij];
    }
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()),
                    decltype(matrix)>::value) {
    if (::nico::chunked_var::every_call_is_taken<
            typename ::nico::chunked_var::plain_result_of_every_call<
                decltype(nico_body_of_the_call())>::type,
            ::nico::chunked_var::call::of_to_array_2d>(matrix)) {
      return ::nico::chunked_var::every_call_taken<
          typename ::nico::chunked_var::plain_result_of_every_call<
              decltype(nico_body_of_the_call())>::type,
          ::nico::chunked_var::call::of_to_array_2d,
          false>(
          [](const auto& nico_matrix) {
            return to_array_2d(nico_matrix);
          },
          matrix);
    }
    //// (agent 087: a plain matrix, column or row of vars, more than min(48, chunk_size - 1) elements, read by chunks:
    ////  chunk by chunk in functions/to_array_1d.hpp, to_array_2d_by_chunks. After the engine's own route above, which
    ////  takes a held matrix; the copy is for the rest)
    if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value
                  && ::nico::chunked_functions::a_rearrangement_takes<std::vector<stan::math::var_value<double>>,
                                                                      std::decay_t<EigMat>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(matrix.size()), matrix)) {
        return ::nico::chunked_functions::to_array_2d_by_chunks<std::vector<std::vector<value_type_t<EigMat>>>>(matrix);
      }
    }
    if constexpr (std::is_same<value_type_t<EigMat>,
                               stan::math::var_value<double>>::value) {
      //// -------------------------------------------------------------------------------------
      //// Route held row-major matrices cleanly and evaluate tall Eigen expressions lazily
      if constexpr (std::is_same<
                        std::decay_t<EigMat>,
                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          const auto& nico_st = reinterpret_cast<
              const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(matrix);
          const bool in_rows = nico_st.nico_in_rows();
          const bool in_cols = nico_st.nico_in_columns()
              && (matrix.cols() == 0
                  || (nico_st.nico_operation_of_the_column(0)
                      & (static_cast<std::uintptr_t>(1) << 50)) == 0);
          const Eigen::Index R = matrix.rows();
          const Eigen::Index C = matrix.cols();
          if (R == 0 || C == 0) {
            return std::vector<std::vector<stan::math::var_value<double>>>(
                static_cast<std::size_t>(R),
                std::vector<stan::math::var_value<double>>(
                    static_cast<std::size_t>(C)));
          }
          if (in_rows) {
            bool all_rows_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              if (nico_st.nico_operation_of_the_row(i) == 0) {
                all_rows_held = false;
                break;
              }
            }
            if (all_rows_held) {
              std::vector<std::vector<stan::math::var_value<double>>> result(
                  static_cast<std::size_t>(R));
              for (Eigen::Index i = 0; i < R; i++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri;
                const std::uintptr_t h = nico_st.nico_operation_of_the_row(i);
                ::nico::auto_chunking::operation_is_shared(h);
                reinterpret_cast<Eigen::DenseStorage<
                    stan::math::var_value<double>, -1, -1, 1, 0>&>(ri).nico_hold(
                    h,
                    C);
                result[static_cast<std::size_t>(i)] = to_array_1d(ri);
              }
              return result;
            }
          }
          if (in_cols) {
            bool all_cols_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              if (nico_st.nico_operation_of_the_column(j) == 0) {
                all_cols_held = false;
                break;
              }
            }
            if (all_cols_held) {
              const bool cut_C = ::nico::auto_chunking::buffer_can_wait(C)
                                 && ::nico::auto_chunking::rows_are_cut(
                                     static_cast<long>(C));
              std::vector<std::vector<stan::math::var_value<double>>> result(
                  static_cast<std::size_t>(R));
              //// (cut TA1: the size test is on R x C, the vars this route makes, not on C alone)
              if (!cut_C && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R * C))) {
                for (Eigen::Index i = 0; i < R; i++) {
                  result[static_cast<std::size_t>(i)].resize(
                      static_cast<std::size_t>(C));
                }
                for (Eigen::Index j = 0; j < C; j++) {
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
                  const std::uintptr_t h = nico_st.nico_operation_of_the_column(j);
                  ::nico::auto_chunking::operation_is_shared(h);
                  reinterpret_cast<Eigen::DenseStorage<
                      stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_hold(
                      h,
                      R);
                  for (Eigen::Index i = 0; i < R; i++) {
                    result[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                        = ::nico::auto_chunking::element_of_a_held_vector(
                            cj,
                            i);
                  }
                }
                return result;
              }
              const Eigen::Index S_c = (C > R) ? C : R;
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_seed
                  = rep_vector(
                      stan::math::var_value<double>(0.0),
                      static_cast<int>(S_c));
              if (!reinterpret_cast<const Eigen::DenseStorage<
                      stan::math::var_value<double>, -1, -1, 1, 0>&>(
                      z_seed).nico_holds_an_operation()) {
                throw std::logic_error(
                    "nico::auto_chunking: to_array_2d requires chunked seed for column-held matrix");
              }
              for (Eigen::Index i = 0; i < R; i++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> acc = z_seed;
                //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
                for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < C; pos += nico_piece) {
                  const Eigen::Index blk = (C - pos < nico_piece) ? (C - pos) : nico_piece;
                  Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index k = 0; k < blk; k++) {
                    Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
                    const std::uintptr_t h
                        = nico_st.nico_operation_of_the_column(pos + k);
                    ::nico::auto_chunking::operation_is_shared(h);
                    reinterpret_cast<Eigen::DenseStorage<
                        stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_hold(
                        h,
                        R);
                    tile.coeffRef(k)
                        = ::nico::auto_chunking::element_of_a_held_vector(
                            cj,
                            i);
                  }
                  acc = append_row(
                      acc,
                      tile);
                }
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_i = tail(
                    acc,
                    static_cast<int>(C));
                result[static_cast<std::size_t>(i)] = to_array_1d(row_i);
              }
              return result;
            }
          }
        }
      } else if constexpr (std::is_same<
                               std::decay_t<EigMat>,
                               Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()
            && reinterpret_cast<const Eigen::DenseStorage<
                   stan::math::var_value<double>, -1, -1, 1, 0>&>(matrix)
                   .nico_holds_an_operation()) {
          const Eigen::Index R = matrix.size();
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> mat_1c;
          auto& mat_st = reinterpret_cast<
              Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(mat_1c);
          mat_st.nico_wait(
              R,
              1);
          const std::uintptr_t h = reinterpret_cast<const Eigen::DenseStorage<
              stan::math::var_value<double>, -1, -1, 1, 0>&>(matrix).nico_operation();
          ::nico::auto_chunking::operation_is_shared(h);
          ::nico::auto_chunking::a_vector_holds_the_operation(h);
          mat_st.nico_hold_the_column(
              0,
              h);
          return to_array_2d(mat_1c);
        }
      } else if constexpr (std::is_same<
                               std::decay_t<EigMat>,
                               Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()
            && reinterpret_cast<const Eigen::DenseStorage<
                   stan::math::var_value<double>, -1, 1, -1, 0>&>(matrix)
                   .nico_holds_an_operation()) {
          std::vector<std::vector<stan::math::var_value<double>>> result(1);
          result[0] = to_array_1d(matrix);
          return result;
        }
      } else {
        if (::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(matrix.rows())) || ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(matrix.cols())))) {
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> nico_eval = matrix;
          return to_array_2d(nico_eval);
        }
      }
    }
    //// (agent 087, 25 Nov, the stop agent 070 found missing: no chunked route took the call: Stan's own whole body
    ////  never runs above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_2d", static_cast<long>(matrix.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_2d", static_cast<long>(matrix.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
