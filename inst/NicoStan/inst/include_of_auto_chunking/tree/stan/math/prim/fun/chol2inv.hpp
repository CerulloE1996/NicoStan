#ifndef STAN_MATH_PRIM_FUN_CHOL2INV_HPP
#define STAN_MATH_PRIM_FUN_CHOL2INV_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/chol2inv_by_columns_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/inv_square.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/crossprod.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/mdivide_left_tri_low.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the inverse of the matrix whose Cholesky factor is L
 *
 * @tparam T type of elements in the matrix
 * @param L Matrix that is a Cholesky factor.
 * @return The matrix inverse of L * L'
 * @throw std::domain_error If the input matrix is not square or
 *  lower triangular
 */
template <typename T, require_eigen_t<T>* = nullptr>
plain_type_t<T> chol2inv(const T& L) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (W-ROUTES 26 Nov: a square plain matrix of vars of more than min(50, chunk_size) elements, read by chunks: Stan's
  ////  own chol2inv by chunks of columns, NicoStan/auto_chunking_in_var/functions/chol2inv_by_columns.hpp)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, -1>>::value) {
    if (::nico::chunked_functions::square_matrix_runs_by_chunks(L)) {
      return ::nico::chunked_functions::chol2inv_by_chunks(L);
    }
  }
  auto nico_body_of_the_call = [&]() -> plain_type_t<T> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("chol2inv", ::nico::chunked_functions::elements_of_an_operand(L));
#endif
  const Eigen::Ref<const plain_type_t<T>>& L_ref = L;
  check_square("chol2inv", "L", L_ref);
  check_lower_triangular("chol2inv", "L", L_ref);
  int K = L.rows();
  using T_result = plain_type_t<T>;
  if (K == 0) {
    return L_ref;
  }
  if (K == 1) {
    T_result X(1, 1);
    X.coeffRef(0) = inv_square(L_ref.coeff(0, 0));
    return X;
  }
  T_result L_inv = mdivide_left_tri<Eigen::Lower>(L_ref);
  T_result X(K, K);
  for (int k = 0; k < K; ++k) {
    X.coeffRef(k, k) = dot_self(L_inv.col(k).tail(K - k).eval());
    for (int j = k + 1; j < K; ++j) {
      int Kmj = K - j;
      X.coeffRef(k, j) = X.coeffRef(j, k) = dot_product(
          L_inv.col(k).tail(Kmj).eval(), L_inv.col(j).tail(Kmj).eval());
    }
  }
  return X;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(L)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_chol2inv>(L)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_chol2inv, false>(
          [](const auto&... nico_a) { return chol2inv(nico_a...); }, L);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(L)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return chol2inv(nico_a...); }(L));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (L.rows() == L.cols() && L.rows() > 1) {
          const Eigen::Index K = L.rows();
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& L_st
              = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(L);
          const bool L_in_cols = L_st.nico_in_columns();
          const bool L_in_rows = L_st.nico_in_rows();
          const bool L_held = L_in_cols || L_in_rows;
          const bool cut_K = (::nico::auto_chunking::buffer_can_wait(K)
                              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K)));
          if (!cut_K && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K))) {
            if (L_in_cols) {
              for (Eigen::Index j = 1; j < K; j++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                    = stan::math::col(
                        L,
                        static_cast<std::size_t>(j + 1));
                const bool cj_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_holds_an_operation();
                for (Eigen::Index i = 0; i < j; i++) {
                  const double u = std::fabs((cj_held
                                              ? ::nico::auto_chunking::element_of_a_held_vector(
                                                  cj,
                                                  i)
                                              : cj.coeff(i))
                                                 .val());
                  if (!(u == 0.0)) {
                    Eigen::Matrix<double, 2, 2> bad;
                    bad(
                        0,
                        0)
                        = 1.0;
                    bad(
                        0,
                        1)
                        = u;
                    bad(
                        1,
                        0)
                        = 0.0;
                    bad(
                        1,
                        1)
                        = 1.0;
                    stan::math::check_lower_triangular(
                        "chol2inv",
                        "L",
                        bad);
                  }
                }
              }
            } else if (L_in_rows) {
              for (Eigen::Index i = 0; i + 1 < K; i++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                    = stan::math::to_vector(stan::math::row(
                        L,
                        static_cast<std::size_t>(i + 1)));
                const bool ri_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(ri).nico_holds_an_operation();
                for (Eigen::Index j = i + 1; j < K; j++) {
                  const double u = std::fabs((ri_held
                                              ? ::nico::auto_chunking::element_of_a_held_vector(
                                                  ri,
                                                  j)
                                              : ri.coeff(j))
                                                 .val());
                  if (!(u == 0.0)) {
                    Eigen::Matrix<double, 2, 2> bad;
                    bad(
                        0,
                        0)
                        = 1.0;
                    bad(
                        0,
                        1)
                        = u;
                    bad(
                        1,
                        0)
                        = 0.0;
                    bad(
                        1,
                        1)
                        = 1.0;
                    stan::math::check_lower_triangular(
                        "chol2inv",
                        "L",
                        bad);
                  }
                }
              }
            } else {
              stan::math::check_lower_triangular(
                  "chol2inv",
                  "L",
                  L);
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, -1> L_inv
                = stan::math::mdivide_left_tri<Eigen::Lower>(L);
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> X
                = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                          K,
                          K);
                  });
            for (Eigen::Index k = 0; k < K; k++) {
              stan::math::var_value<double> d(0.0);
              for (Eigen::Index i = k; i < K; i++) {
                const stan::math::var_value<double> v = L_inv.coeff(
                    i,
                    k);
                d = d + v * v;
              }
              X.coeffRef(
                  k,
                  k)
                  = d;
              for (Eigen::Index j = k + 1; j < K; j++) {
                stan::math::var_value<double> s(0.0);
                for (Eigen::Index i = j; i < K; i++) {
                  s = s
                      + L_inv.coeff(
                            i,
                            k)
                            * L_inv.coeff(
                                i,
                                j);
                }
                X.coeffRef(
                    k,
                    j)
                    = s;
                X.coeffRef(
                    j,
                    k)
                    = s;
              }
            }
            return X;
          }
          if (cut_K && (L_held || ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)))) {
            if (L_in_cols) {
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_chk
                  = stan::math::rep_vector(
                      stan::math::var_value<double>(0.0),
                      static_cast<int>(K));
              if (reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(z_chk).nico_holds_an_operation()) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> o_chk
                    = stan::math::rep_vector(
                        stan::math::var_value<double>(1.0),
                        static_cast<int>(K));
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> w_lt
                    = stan::math::append_row(
                        o_chk,
                        z_chk);
                for (Eigen::Index j = 1; j < K; j++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                      = stan::math::col(
                          L,
                          static_cast<std::size_t>(j + 1));
                  double u = 0.0;
                  if (j == 1) {
                    u = std::fabs(::nico::auto_chunking::element_of_a_held_vector(
                                      cj,
                                      0)
                                      .val());
                  } else {
                    const Eigen::Matrix<stan::math::var_value<double>, -1, 1> m_lt
                        = stan::math::segment(
                            w_lt,
                            static_cast<std::size_t>(K - j + 1),
                            static_cast<std::size_t>(K));
                    const auto sum_abs = [](const auto& v_in) {
                      return sum(fabs(v_in));
                    };
                    u = sum_abs(
                            stan::math::elt_multiply(
                                cj,
                                m_lt))
                            .val();
                  }
                  if (!(u == 0.0)) {
                    Eigen::Matrix<double, 2, 2> bad;
                    bad(
                        0,
                        0)
                        = 1.0;
                    bad(
                        0,
                        1)
                        = u;
                    bad(
                        1,
                        0)
                        = 0.0;
                    bad(
                        1,
                        1)
                        = 1.0;
                    stan::math::check_lower_triangular(
                        "chol2inv",
                        "L",
                        bad);
                  }
                }
              } else {
                for (Eigen::Index j = 1; j < K; j++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                      = stan::math::col(
                          L,
                          static_cast<std::size_t>(j + 1));
                  for (Eigen::Index i = 0; i < j; i++) {
                    const double u = std::fabs(::nico::auto_chunking::element_of_a_held_vector(
                                                   cj,
                                                   i)
                                                   .val());
                    if (!(u == 0.0)) {
                      Eigen::Matrix<double, 2, 2> bad;
                      bad(
                          0,
                          0)
                          = 1.0;
                      bad(
                          0,
                          1)
                          = u;
                      bad(
                          1,
                          0)
                          = 0.0;
                      bad(
                          1,
                          1)
                          = 1.0;
                      stan::math::check_lower_triangular(
                          "chol2inv",
                          "L",
                          bad);
                    }
                  }
                }
              }
            } else if (L_in_rows) {
              for (Eigen::Index i = 0; i + 1 < K; i++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                    = stan::math::to_vector(stan::math::row(
                        L,
                        static_cast<std::size_t>(i + 1)));
                const Eigen::Index rem = K - 1 - i;
                const auto sum_abs = [](const auto& v_in) {
                  return sum(fabs(v_in));
                };
                const double u = (rem == 1)
                    ? std::fabs(::nico::auto_chunking::element_of_a_held_vector(
                                    ri,
                                    K - 1)
                                    .val())
                    : sum_abs(
                          stan::math::tail(
                              ri,
                              static_cast<int>(rem)))
                          .val();
                if (!(u == 0.0)) {
                  Eigen::Matrix<double, 2, 2> bad;
                  bad(
                      0,
                      0)
                      = 1.0;
                  bad(
                      0,
                      1)
                      = u;
                  bad(
                      1,
                      0)
                      = 0.0;
                  bad(
                      1,
                      1)
                      = 1.0;
                  stan::math::check_lower_triangular(
                      "chol2inv",
                      "L",
                      bad);
                }
              }
            } else {
              stan::math::check_lower_triangular(
                  "chol2inv",
                  "L",
                  L);
            }
            const auto run_chol2inv_held = [](const auto& l_in) {
              return crossprod(mdivide_left_tri_low(l_in));
            };
            return run_chol2inv_held(L);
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
