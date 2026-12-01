#ifndef STAN_MATH_REV_FUN_TCROSSPROD_HPP
#define STAN_MATH_REV_FUN_TCROSSPROD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/tcrossprod_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <algorithm>
#include <array>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/tcrossprod.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/row.hpp>
#endif

namespace stan {
namespace math {

/**
 * Returns the result of post-multiplying a matrix by its
 * own transpose.
 *
 * @tparam T Type of the matrix
 * @param M Matrix to multiply.
 * @return M times its transpose.
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline auto tcrossprod(const T& M) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 087, 25 Nov: a var_value matrix, or a plain matrix of vars read by chunks, its K x K result or its K x J
  ////  operand more than min(50, chunk_size) elements: chunk by chunk over the result's columns in
  ////  functions/multiply.hpp, tcrossprod_of_vars_by_chunks)
  const long nico_elements = std::max(static_cast<long>(M.rows()) * static_cast<long>(M.rows()),
                                      static_cast<long>(M.size()));
  if constexpr (::nico::chunked_functions::tcrossprod_takes<T>()) {
    if (::nico::chunked_functions::runs_by_chunks(nico_elements)) {
      if constexpr (is_var_matrix<T>::value) {
        return ::nico::chunked_functions::tcrossprod_of_vars_by_chunks(M);
      } else if constexpr (std::is_same<std::decay_t<T>,
                                        Eigen::Transpose<const Eigen::Matrix<stan::math::var, -1, -1>>>::value
                           || std::is_same<std::decay_t<T>,
                                           Eigen::Transpose<const Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>>>>::value) {
        //// (cut CR1: stock crossprod's tcrossprod(M.transpose()), its nested matrix read by chunks; cut CR2: also of a
        ////  Map of one, a matrix parameter as stanc gives it)
        if (::nico::chunked_functions::a_rearrangement_reads_by_chunks(M.nestedExpression())) {
          return ::nico::chunked_functions::tcrossprod_of_vars_by_chunks(M);
        }
      } else {
        if (::nico::chunked_functions::a_rearrangement_reads_by_chunks(M)) {
          return ::nico::chunked_functions::tcrossprod_of_vars_by_chunks(M);
        }
      }
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("tcrossprod", nico_elements);
#endif

  using ret_type = return_var_matrix_t<
      Eigen::Matrix<double, T::RowsAtCompileTime, T::RowsAtCompileTime>, T>;
  arena_t<T> arena_M = M;
  //// (the two old routes of a fixed width of 32 (one for at most 7 rows, one for more), with stores made in the
  ////  call, removed 25 Nov: Stan's own body below; the file before the edit:
  ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: what reaches Stan's own body bigger than min(50,
  ////  chunk_size) stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: tcrossprod of a matrix of vars no route takes, bigger than min(50, chunk_size), cannot run by "
      "chunks yet", static_cast<long>(M.size()));
#endif
  arena_t<ret_type> res = arena_M.val_op() * arena_M.val_op().transpose();

  if (likely(M.size() > 0)) {
    reverse_pass_callback([res, arena_M]() mutable {
      arena_M.adj()
          += (res.adj_op() + res.adj_op().transpose()) * arena_M.val_op();
    });
  }

  return ret_type(res);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(M)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tcrossprod>(M)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tcrossprod, false>(
          [](const auto&... nico_a) { return tcrossprod(nico_a...); }, M);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(M)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return tcrossprod(nico_a...); }(M));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const Eigen::Index K = M.rows();
        const Eigen::Index J = M.cols();
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        if (K > 0 && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K)) && J > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(J)) || nico_is_held(M))
            && ::nico::auto_chunking::buffer_can_wait(J)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(J))) {
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> out(K, K);
          for (Eigen::Index i = 0; i < K; i++) {
            const Eigen::Matrix<stan::math::var_value<double>, 1, -1> ri = stan::math::row(M, static_cast<int>(i + 1));
            out.coeffRef(i, i) = stan::math::dot_self(ri);
            for (Eigen::Index l = i + 1; l < K; l++) {
              const stan::math::var v = stan::math::dot_product(ri, stan::math::row(M, static_cast<int>(l + 1)));
              out.coeffRef(i, l) = v;
              out.coeffRef(l, i) = v;
            }
          }
          return out;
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
