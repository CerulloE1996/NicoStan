#ifndef STAN_MATH_PRIM_FUN_READ_CORR_L_HPP
#define STAN_MATH_PRIM_FUN_READ_CORR_L_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <cstddef>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the Cholesky factor of the correlation matrix of the
 * specified dimensionality corresponding to the specified
 * canonical partial correlations.
 *
 * It is generally better to work with the Cholesky factor rather
 * than the correlation matrix itself when the determinant,
 * inverse, etc. of the correlation matrix is needed for some
 * statistical calculation.
 *
 * <p>See <code>read_corr_matrix(Array, size_t, T)</code>
 * for more information.
 *
 * @tparam T type of the array (must be derived from \c Eigen::ArrayBase and
 * have one compile-time dimension equal to 1)
 * @param CPCs The (K choose 2) canonical partial correlations in
 * (-1, 1).
 * @param K Dimensionality of correlation matrix.
 * @return Cholesky factor of correlation matrix for specified
 * canonical partial correlations.
 */
template <typename T, require_eigen_vector_t<T>* = nullptr>
Eigen::Matrix<value_type_t<T>, -1, -1> read_corr_L(
    const T& CPCs,  // on (-1, 1)
    size_t K) {
  using T_scalar = value_type_t<T>;
  if (K == 0) {
    return {};
  }
  if (K == 1) {
    return Eigen::Matrix<T_scalar, -1, -1>::Identity(1,
                                                                             1);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/read_corr_L.hpp: the K K elements of L more than min(50, chunk_size)
  ////  during an evaluation, the CPCs a plain column read by chunks; the result an empty matrix the engine then holds
  ////  over two stores of the evaluation, no element of its own)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T, T>::value
                && std::is_same<value_type_t<T>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, static_cast<const T*>(nullptr),
                                                                        static_cast<long>(K))) {
      std::decay_t<decltype(read_corr_L(CPCs, K))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, static_cast<const T*>(nullptr),
                                                                 static_cast<long>(K), false,
                                                                 static_cast<var*>(nullptr));
      return nico_result;
    }
  }
  if constexpr (!is_constant_all<T>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()) {
      using v_t = value_type_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, 1, -1>>::value) {
        const bool rv_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(CPCs)
                                 .nico_holds_an_operation();
        if (rv_held
            || (K > 7 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(K))
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K)))) {
          return read_corr_L(to_vector(CPCs), K);
        }
      }
      bool is_held = false;
      if constexpr (std::is_same<std::decay_t<T>, vec_t>::value) {
        is_held = reinterpret_cast<const col_st_t&>(CPCs).nico_holds_an_operation();
      }
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<T>, vec_t>::value) {
        const Eigen::Index Ki = static_cast<Eigen::Index>(K);
        if ((Ki > 7 || is_held) && ::nico::auto_chunking::buffer_can_wait(Ki)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(Ki))) {
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          bool out_init = false;
          bool all_held = true;
          vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(Ki));
          vec_t c0 = segment(CPCs, static_cast<size_t>(1), static_cast<size_t>(Ki - 1));
          vec_t col0 = append_row(v_t(1.0), c0);
          if (!reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()
              || !reinterpret_cast<const col_st_t&>(col0).nico_holds_an_operation()) {
            all_held = false;
          } else {
            out_st.nico_wait(Ki, Ki);
            out_init = true;
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(col0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_column(0, h0);
            vec_t acc = append_row(v_t(0.0), subtract(1.0, square(c0)));
            size_t pos_c = static_cast<size_t>(Ki - 1);
            for (Eigen::Index j = 1; j < Ki - 1; j++) {
              const Eigen::Index pull = Ki - 1 - j;
              const v_t dj = sqrt(::nico::auto_chunking::element_of_a_held_vector(acc, j));
              vec_t acc_tail = tail(acc, static_cast<int>(pull));
              vec_t cj = segment(CPCs, pos_c + 1, static_cast<size_t>(pull));
              pos_c += static_cast<size_t>(pull);
              vec_t sub_j = elt_multiply(cj, sqrt(acc_tail));
              vec_t z_pref = head(z_full, static_cast<int>(j));
              vec_t col_j = append_row(append_row(z_pref, dj), sub_j);
              if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hj = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
              ::nico::auto_chunking::operation_is_shared(hj);
              ::nico::auto_chunking::a_vector_holds_the_operation(hj);
              out_st.nico_hold_the_column(j, hj);
              vec_t acc_new_tail = elt_multiply(acc_tail, subtract(1.0, square(cj)));
              vec_t z_pref_next = head(z_full, static_cast<int>(j + 1));
              acc = append_row(z_pref_next, acc_new_tail);
              if (!reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
            }
            if (all_held) {
              const v_t d_last = sqrt(::nico::auto_chunking::element_of_a_held_vector(acc, Ki - 1));
              vec_t col_last = append_row(head(z_full, static_cast<int>(Ki - 1)), d_last);
              if (!reinterpret_cast<const col_st_t&>(col_last).nico_holds_an_operation()) {
                all_held = false;
              } else {
                const std::uintptr_t hl = reinterpret_cast<const col_st_t&>(col_last).nico_operation();
                ::nico::auto_chunking::operation_is_shared(hl);
                ::nico::auto_chunking::a_vector_holds_the_operation(hl);
                out_st.nico_hold_the_column(Ki - 1, hl);
              }
            }
          }
          if (all_held && out_init) {
            return out;
          }
        }
      }
      auto get_cpc = [&](size_t idx) -> T_scalar {
        if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, -1, 1>>::value) {
          if (is_held) {
            return ::nico::auto_chunking::element_of_a_held_vector(
                CPCs, static_cast<Eigen::Index>(idx));
          }
        }
        return CPCs.coeff(static_cast<Eigen::Index>(idx));
      };
      Eigen::Matrix<T_scalar, -1, -1> L = ::nico::chunked_var::stans_own_body([&]() {
        return Eigen::Matrix<T_scalar, -1, -1>(static_cast<Eigen::Index>(K),
                                               static_cast<Eigen::Index>(K));
      });
      for (size_t cj = 2; cj < K; cj++) {
        for (size_t ri = 1; ri < cj; ri++) {
          L.coeffRef(static_cast<Eigen::Index>(ri), static_cast<Eigen::Index>(cj)) = T_scalar(0.0);
        }
      }
      L.coeffRef(0, 0) = 1.0;
      size_t pos = 0;
      for (size_t r = 1; r < K; r++) {
        const T_scalar c = get_cpc(pos++);
        L.coeffRef(static_cast<Eigen::Index>(r), 0) = c;
        L.coeffRef(0, static_cast<Eigen::Index>(r)) = T_scalar(1.0) - square(c);
      }
      for (size_t i = 1; i < (K - 1); i++) {
        L.coeffRef(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i))
            = sqrt(L.coeff(0, static_cast<Eigen::Index>(i)));
        L.coeffRef(0, static_cast<Eigen::Index>(i)) = 0.0;
        for (size_t r = i + 1; r < K; r++) {
          const T_scalar c = get_cpc(pos++);
          const T_scalar a = L.coeff(0, static_cast<Eigen::Index>(r));
          L.coeffRef(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(i))
              = c * sqrt(a);
          L.coeffRef(0, static_cast<Eigen::Index>(r)) = a * (T_scalar(1.0) - square(c));
        }
      }
      L.coeffRef(static_cast<Eigen::Index>(K - 1), static_cast<Eigen::Index>(K - 1))
          = sqrt(L.coeff(0, static_cast<Eigen::Index>(K - 1)));
      L.coeffRef(0, static_cast<Eigen::Index>(K - 1)) = 0.0;
      return L;
    }
  }
#endif
  using std::sqrt;
  Eigen::Array<T_scalar, -1, 1> temp;
  Eigen::Array<T_scalar, -1, 1> acc(K - 1);
  acc.setOnes();
  // Cholesky factor of correlation matrix
  Eigen::Matrix<T_scalar, -1, -1> L(K, K);
  L.setZero();

  size_t position = 0;
  size_t pull = K - 1;

  L(0, 0) = 1.0;
  L.col(0).tail(pull) = temp = CPCs.head(pull);
  acc.tail(pull) = T_scalar(1.0) - temp.square();
  for (size_t i = 1; i < (K - 1); i++) {
    position += pull;
    pull--;
    temp = CPCs.segment(position, pull);
    L(i, i) = sqrt(acc(i - 1));
    L.col(i).tail(pull) = temp * acc.tail(pull).sqrt();
    acc.tail(pull) *= T_scalar(1.0) - temp.square();
  }
  L(K - 1, K - 1) = sqrt(acc(K - 2));
  return L;
}

/**
 * Return the Cholesky factor of the correlation matrix of the
 * specified dimensionality corresponding to the specified
 * canonical partial correlations, incrementing the specified
 * scalar reference with the log absolute determinant of the
 * Jacobian of the transformation.
 *
 * <p>The implementation is Ben Goodrich's Cholesky
 * factor-based approach to the C-vine method of:
 *
 * <ul><li> Daniel Lewandowski, Dorota Kurowicka, and Harry Joe,
 * Generating random correlation matrices based on vines and
 * extended onion method Journal of Multivariate Analysis 100
 * (2009) 1989–2001 </li></ul>
 *
 * @tparam T type of the array (must be derived from \c Eigen::ArrayBase and
 * have one compile-time dimension equal to 1)
 * @param CPCs The (K choose 2) canonical partial correlations in
 * (-1, 1).
 * @param K Dimensionality of correlation matrix.
 * @param log_prob Reference to variable to increment with the log
 * Jacobian determinant.
 * @return Cholesky factor of correlation matrix for specified
 * partial correlations.
 */
template <typename T, require_eigen_vector_t<T>* = nullptr>
Eigen::Matrix<value_type_t<T>, -1, -1> read_corr_L(
    const T& CPCs, size_t K, value_type_t<T>& log_prob) {
  using T_scalar = value_type_t<T>;
  if (K == 0) {
    return {};
  }
  if (K == 1) {
    return Eigen::Matrix<T_scalar, -1, -1>::Identity(1,
                                                                             1);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/read_corr_L.hpp: the K K elements of L more than min(50, chunk_size)
  ////  during an evaluation, the CPCs a plain column read by chunks; log_prob += its term through the route's node; the
  ////  result an empty matrix the engine then holds over two stores of the evaluation, no element of its own)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T, T>::value
                && std::is_same<value_type_t<T>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, static_cast<const T*>(nullptr),
                                                                        static_cast<long>(K))) {
      std::decay_t<decltype(read_corr_L(CPCs, K))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, static_cast<const T*>(nullptr),
                                                                 static_cast<long>(K), false, &log_prob);
      return nico_result;
    }
  }
  if constexpr (!is_constant_all<T>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()) {
      using v_t = value_type_t<T>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, 1, -1>>::value) {
        const bool rv_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(CPCs)
                                 .nico_holds_an_operation();
        if (rv_held
            || (K > 7 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(K))
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K)))) {
          return read_corr_L(to_vector(CPCs), K, log_prob);
        }
      }
      bool is_held = false;
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, -1, 1>>::value) {
        is_held = reinterpret_cast<const col_st_t&>(CPCs).nico_holds_an_operation();
      }
      if (K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K))) {
        auto get_cpc = [&](size_t idx) -> T_scalar {
          if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, -1, 1>>::value) {
            if (is_held) {
              return ::nico::auto_chunking::element_of_a_held_vector(
                  CPCs, static_cast<Eigen::Index>(idx));
            }
          }
          return CPCs.coeff(static_cast<Eigen::Index>(idx));
        };
        Eigen::Matrix<T_scalar, -1, -1> L = ::nico::chunked_var::stans_own_body([&]() {
          return Eigen::Matrix<T_scalar, -1, -1>(static_cast<Eigen::Index>(K),
                                                 static_cast<Eigen::Index>(K));
        });
        for (size_t cj = 2; cj < K; cj++) {
          for (size_t ri = 1; ri < cj; ri++) {
            L.coeffRef(static_cast<Eigen::Index>(ri), static_cast<Eigen::Index>(cj)) = T_scalar(0.0);
          }
        }
        L.coeffRef(0, 0) = 1.0;
        size_t pos = 0;
        T_scalar acc = 0.0;
        const double mult0 = (K > 2) ? static_cast<double>(K - 2) : 0.0;
        for (size_t r = 1; r < K; r++) {
          const T_scalar c = get_cpc(pos++);
          const T_scalar c2 = square(c);
          if (K > 2) {
            acc += mult0 * log1m(c2);
          }
          L.coeffRef(static_cast<Eigen::Index>(r), 0) = c;
          L.coeffRef(0, static_cast<Eigen::Index>(r)) = T_scalar(1.0) - c2;
        }
        for (size_t i = 1; i < (K - 1); i++) {
          L.coeffRef(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i))
              = sqrt(L.coeff(0, static_cast<Eigen::Index>(i)));
          L.coeffRef(0, static_cast<Eigen::Index>(i)) = 0.0;
          const bool add_jac = (i + 2 < K);
          const double mult = add_jac ? static_cast<double>(K - i - 2) : 0.0;
          for (size_t r = i + 1; r < K; r++) {
            const T_scalar c = get_cpc(pos++);
            const T_scalar c2 = square(c);
            if (add_jac) {
              acc += mult * log1m(c2);
            }
            const T_scalar a = L.coeff(0, static_cast<Eigen::Index>(r));
            L.coeffRef(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(i))
                = c * sqrt(a);
            L.coeffRef(0, static_cast<Eigen::Index>(r)) = a * (T_scalar(1.0) - c2);
          }
        }
        L.coeffRef(static_cast<Eigen::Index>(K - 1), static_cast<Eigen::Index>(K - 1))
            = sqrt(L.coeff(0, static_cast<Eigen::Index>(K - 1)));
        L.coeffRef(0, static_cast<Eigen::Index>(K - 1)) = 0.0;
        log_prob += 0.5 * acc;
        return L;
      }
      if constexpr (std::is_same<std::decay_t<T>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        if (is_held) {
          size_t pos_h = 0;
          v_t acc_h = 0.0;
          for (size_t k = 1; k <= (K - 2); k++) {
            const size_t pull = K - k;
            const double mult = static_cast<double>(K - k - 1);
            if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(pull))
                && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(pull))
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(pull))) {
              acc_h += mult * sum(log1m(square(segment(CPCs, pos_h + 1, pull))));
            } else {
              for (size_t j = 0; j < pull; j++) {
                acc_h += mult * log1m(square(
                    ::nico::auto_chunking::element_of_a_held_vector(
                        CPCs, static_cast<Eigen::Index>(pos_h + j))));
              }
            }
            pos_h += pull;
          }
          log_prob += 0.5 * acc_h;
          return read_corr_L(CPCs, K);
        }
      }
    }
  }
#endif
  const Eigen::Ref<const plain_type_t<T>>& CPCs_ref = CPCs;
  size_t pos = 0;
  T_scalar acc = 0;
  // no need to abs() because this Jacobian determinant
  // is strictly positive (and triangular)
  // see inverse of Jacobian in equation 11 of LKJ paper
  for (size_t k = 1; k <= (K - 2); k++) {
    for (size_t i = k + 1; i <= K; i++) {
      acc += (K - k - 1) * log1m(square(CPCs_ref(pos)));
      pos++;
    }
  }

  log_prob += 0.5 * acc;
  return read_corr_L(CPCs_ref, K);
}

}  // namespace math
}  // namespace stan

#endif
