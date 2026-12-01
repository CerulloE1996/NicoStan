#ifndef STAN_MATH_PRIM_FUN_CROSSPROD_HPP
#define STAN_MATH_PRIM_FUN_CROSSPROD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/tcrossprod.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the result of pre-multiplying a matrix by its
 * own transpose.
 *
 * @tparam EigMat type of the matrix (must be derived from \c Eigen::MatrixBase)
 * @param M Matrix to multiply.
 * @return Transpose of M times M
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline auto crossprod(const EigMat& M) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, EigMat::ColsAtCompileTime, EigMat::ColsAtCompileTime> {
#endif
  return tcrossprod(M.transpose());
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(M)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (cut CP2: a plain matrix of vars, or a Map of one, goes to stock's own line tcrossprod(M.transpose()) before
    ////  every_call_is_taken, which has no route of its own for crossprod and would stop it unchunked; tcrossprod's own
    ////  chunked route takes it, or its named stop, rev/fun/tcrossprod.hpp)
    if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                  && (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                      || std::is_same<std::decay_t<EigMat>,
                                      Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>::value)) {
      return nico_plain_of_the_call(tcrossprod(M.transpose()));
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_crossprod>(M)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_crossprod, false>(
          [](const auto&... nico_a) { return crossprod(nico_a...); }, M);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(M)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return crossprod(nico_a...); }(M));
    } else {
      //// (cut CR2: EigMat also a Map of a plain matrix of vars, a matrix parameter as stanc gives it, read where it is)
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat>,
                                        Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>::value)) {
        //// (cut CP1, cdb946f3's 03:5x: stock's own line, tcrossprod(M.transpose()); tcrossprod's own chunked route takes
        ////  it, or its named stop, rev/fun/tcrossprod.hpp :57)
        //// (cut CP2: that return now stands before every_call_is_taken above; these types never reach here)
//// (the routes of our own writing before CP1, add(L_half, transpose(L_half)) and multiply(transpose(M), M): kept,
//// never compiled)
#if 0
        using v_t = value_type_t<EigMat>;
        using vec_t = Eigen::Matrix<v_t, -1, 1>;
        using mat_t = Eigen::Matrix<v_t, -1, -1>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const auto& M_st = reinterpret_cast<const mat_st_t&>(M);
        const bool M_in_cols = M_st.nico_in_columns();
        const bool M_in_rows = M_st.nico_in_rows();
        const Eigen::Index R = M.rows();
        const Eigen::Index C = M.cols();
        if (R > 0 && C > 0) {
          if ((M_in_cols || M_in_rows || ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)))
              && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            const bool cut_C = (::nico::auto_chunking::buffer_can_wait(C)
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C)));
            if (!cut_C && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C * C))) {
              mat_t out = ::nico::chunked_var::stans_own_body([&]() -> mat_t {
                return mat_t(
                    C,
                    C);
              });
              for (Eigen::Index j = 0; j < C; j++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                    = stan::math::col(
                        M,
                        static_cast<std::size_t>(j + 1));
                out.coeffRef(
                    j,
                    j)
                    = stan::math::dot_self(cj);
                for (Eigen::Index i = j + 1; i < C; i++) {
                  const stan::math::var_value<double> dp
                      = stan::math::dot_product(
                          stan::math::col(
                              M,
                              static_cast<std::size_t>(i + 1)),
                          cj);
                  out.coeffRef(
                      i,
                      j)
                      = dp;
                  out.coeffRef(
                      j,
                      i)
                      = dp;
                }
              }
              return out;
            }
            if (cut_C) {
              const Eigen::Index seed_len = std::max<Eigen::Index>(
                  65,
                  C);
              const Eigen::Matrix<stan::math::var_value<double>, -1, 1> seed
                  = stan::math::rep_vector(
                      stan::math::var_value<double>(0.0),
                      static_cast<int>(seed_len));
              if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
                Eigen::Matrix<stan::math::var_value<double>, -1, -1> L_half;
                Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& out_st
                    = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(L_half);
                bool out_init = false;
                bool ok = true;
                for (Eigen::Index j = 0; j < C; j++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                      = stan::math::col(
                          M,
                          static_cast<std::size_t>(j + 1));
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> acc = seed;
                  if (j > 0) {
                    acc = stan::math::append_row(
                        acc,
                        stan::math::head(
                            seed,
                            static_cast<std::size_t>(j)));
                  }
                  //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
                  for (Eigen::Index i0 = j, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < C; i0 += nico_piece) {
                    const Eigen::Index blk = (C - i0 < nico_piece) ? (C - i0) : nico_piece;
                    Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                    for (Eigen::Index k = 0; k < blk; k++) {
                      const Eigen::Index i = i0 + k;
                      chunk_v.coeffRef(k) = (i == j)
                          ? (stan::math::var_value<double>(0.5) * stan::math::dot_self(cj))
                          : stan::math::dot_product(
                              stan::math::col(
                                  M,
                                  static_cast<std::size_t>(i + 1)),
                              cj);
                    }
                    acc = stan::math::append_row(
                        acc,
                        chunk_v);
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
                      = stan::math::tail(
                          acc,
                          static_cast<int>(C));
                  if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                    ok = false;
                    break;
                  }
                  if (!out_init) {
                    out_st.nico_wait(
                        C,
                        C);
                    out_init = true;
                  }
                  const std::uintptr_t h
                      = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_column(
                      j,
                      h);
                }
                if (ok && out_init) {
                  return stan::math::add(
                      L_half,
                      stan::math::transpose(L_half));
                }
              }
            }
          }
          if ((((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || M_in_cols || M_in_rows) && ::nico::auto_chunking::buffer_can_wait(R)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R)))
               || ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || M_in_cols || M_in_rows) && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))))) {
            return stan::math::multiply(
                stan::math::transpose(M),
                M);
          }
        }
#endif  //// (end of the routes before CP1)
      }
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "crossprod", static_cast<long>(M.cols() * M.cols() > M.size() ? M.cols() * M.cols() : M.size()));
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
