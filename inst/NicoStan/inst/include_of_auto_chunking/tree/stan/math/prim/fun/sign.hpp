#ifndef STAN_MATH_PRIM_FUN_SIGN_HPP
#define STAN_MATH_PRIM_FUN_SIGN_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sign_declared.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/minus.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/step.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>

namespace stan {
namespace math {

// returns 1 if NaN is passed in.
template <typename T, require_stan_scalar_t<T>* = nullptr>
inline int sign(const T& z) {
  return (z == 0) ? 0 : z < 0 ? -1 : 1;
}

/**
 * Structure to wrap `sign()` so it can be vectorized.
 */
struct sign_fun {
  /**
   * Return the sign of the specified argument.
   *
   * @tparam T type of argument
   * @param x argument
   * @return sign of the argument.
   */
  template <typename T>
  static inline int fun(const T& x) {
    return sign(x);
  }
};

/**
 * Return the elementwise application of `sign()` to
 * specified argument container.
 *
 * @tparam T type of container
 * @param x container
 * @return Elementwise sign of members of container.
 */
template <typename T, require_container_t<T>* = nullptr>
inline auto sign(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 088, 25 Nov: a plain column of vars: its n ints in the storage made once, chunk by chunk, given as a view,
  ////  functions/sign.hpp; that file stops with the error naming it when a column bigger than min(50, chunk_size) is not
  ////  read by chunks. Every other container: the routes below, kept)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    return ::nico::chunked_functions::sign_by_chunks(x);
  } else {
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
  if constexpr (is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sign", ::nico::chunked_functions::elements_of_an_operand(x));
  }
#endif
  return apply_scalar_unary<sign_fun, T>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()),
                    decltype(x)>::value) {
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<
                      decltype(x)>::value) {
      return typename ::nico::chunked_var::plain_result_of_every_call<
          decltype(nico_body_of_the_call())>::type(
          [](const auto&... nico_a) { return stan::math::sign(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<
                        typename stan::value_type<T>::type,
                        stan::math::var_value<double>>::value) {
        if constexpr (std::is_same<
                          typename std::decay<T>::type,
                          Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
          if (x.size() > 0
              && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size()))
                  || reinterpret_cast<const Eigen::DenseStorage<
                         stan::math::var_value<double>,
                         -1,
                         -1,
                         1,
                         0>&>(x).nico_holds_an_operation())
              && ::nico::auto_chunking::buffer_can_wait(x.size())
              && ::nico::auto_chunking::rows_are_cut(
                  static_cast<long>(x.size()))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> result
                = stan::math::subtract(
                    stan::math::step(x),
                    stan::math::step(
                        stan::math::minus(x)));
            if (reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(result).nico_holds_an_operation()) {
              return result;
            }
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T>::type,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
          if (x.size() > 0
              && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size()))
                  || reinterpret_cast<const Eigen::DenseStorage<
                         stan::math::var_value<double>,
                         -1,
                         1,
                         -1,
                         0>&>(x).nico_holds_an_operation())
              && ::nico::auto_chunking::buffer_can_wait(x.size())
              && ::nico::auto_chunking::rows_are_cut(
                  static_cast<long>(x.size()))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> res
                = stan::math::sign(stan::math::to_vector(x));
            if (reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(res).nico_holds_an_operation()) {
              return stan::math::transpose(res);
            }
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T>::type,
                                 std::vector<stan::math::var_value<double>>>::value) {
          if (x.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(
                  static_cast<Eigen::Index>(x.size()))
              && ::nico::auto_chunking::rows_are_cut(
                  static_cast<long>(x.size()))
              && (::nico::auto_chunking::is_a_held_op_array(x)
                  || ::nico::auto_chunking::is_a_nuisance_array(x))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> res
                = stan::math::sign(stan::math::to_vector(x));
            if (reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(res).nico_holds_an_operation()) {
              return stan::math::to_array_1d(res);
            }
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T>::type,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const Eigen::DenseStorage<
              stan::math::var_value<double>,
              -1,
              -1,
              -1,
              0>& st = reinterpret_cast<const Eigen::DenseStorage<
              stan::math::var_value<double>,
              -1,
              -1,
              -1,
              0>&>(x);
          const Eigen::Index R = x.rows();
          const Eigen::Index C = x.cols();
          if (R > 0
              && C > 0
              && st.nico_in_rows()
              && ::nico::auto_chunking::buffer_can_wait(C)
              && ::nico::auto_chunking::rows_are_cut(
                  static_cast<long>(C))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> r0
                = stan::math::sign(
                    stan::math::to_vector(
                        stan::math::row(
                            x,
                            static_cast<std::size_t>(1))));
            if (reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(r0).nico_holds_an_operation()) {
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
              Eigen::DenseStorage<
                  stan::math::var_value<double>,
                  -1,
                  -1,
                  -1,
                  0>& out_st = reinterpret_cast<Eigen::DenseStorage<
                  stan::math::var_value<double>,
                  -1,
                  -1,
                  -1,
                  0>&>(out);
              out_st.nico_wait_in_rows(
                  R,
                  C);
              const std::uintptr_t h0 = reinterpret_cast<const Eigen::DenseStorage<
                  stan::math::var_value<double>,
                  -1,
                  -1,
                  1,
                  0>&>(r0).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h0);
              ::nico::auto_chunking::a_vector_holds_the_operation(h0);
              out_st.nico_hold_the_row(
                  0,
                  h0);
              bool all_held = true;
              for (Eigen::Index i = 1; i < R; i++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                    = stan::math::sign(
                        stan::math::to_vector(
                            stan::math::row(
                                x,
                                static_cast<std::size_t>(i + 1))));
                if (!reinterpret_cast<const Eigen::DenseStorage<
                        stan::math::var_value<double>,
                        -1,
                        -1,
                        1,
                        0>&>(ri).nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                const std::uintptr_t h = reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(ri).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_row(
                    i,
                    h);
              }
              if (all_held) {
                return out;
              }
            }
          } else if (R > 0
                     && C > 0
                     && !st.nico_in_rows()
                     && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || st.nico_in_columns())
                     && ::nico::auto_chunking::buffer_can_wait(R)
                     && ::nico::auto_chunking::rows_are_cut(
                         static_cast<long>(R))) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> c0
                = stan::math::sign(
                    stan::math::col(
                        x,
                        static_cast<std::size_t>(1)));
            if (reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(c0).nico_holds_an_operation()) {
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
              Eigen::DenseStorage<
                  stan::math::var_value<double>,
                  -1,
                  -1,
                  -1,
                  0>& out_st = reinterpret_cast<Eigen::DenseStorage<
                  stan::math::var_value<double>,
                  -1,
                  -1,
                  -1,
                  0>&>(out);
              out_st.nico_wait(
                  R,
                  C);
              const std::uintptr_t h0 = reinterpret_cast<const Eigen::DenseStorage<
                  stan::math::var_value<double>,
                  -1,
                  -1,
                  1,
                  0>&>(c0).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h0);
              ::nico::auto_chunking::a_vector_holds_the_operation(h0);
              out_st.nico_hold_the_column(
                  0,
                  h0);
              bool all_held = true;
              for (Eigen::Index j = 1; j < C; j++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                    = stan::math::sign(
                        stan::math::col(
                            x,
                            static_cast<std::size_t>(j + 1)));
                if (!reinterpret_cast<const Eigen::DenseStorage<
                        stan::math::var_value<double>,
                        -1,
                        -1,
                        1,
                        0>&>(cj).nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                const std::uintptr_t h = reinterpret_cast<const Eigen::DenseStorage<
                    stan::math::var_value<double>,
                    -1,
                    -1,
                    1,
                    0>&>(cj).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_column(
                    j,
                    h);
              }
              if (all_held) {
                return out;
              }
            }
          }
        }
      }
      return typename ::nico::chunked_var::plain_result_of_every_call<
          decltype(nico_body_of_the_call())>::type(
          ::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }  // (agent 088: the else of the column-of-vars route above)
#endif
}

}  // namespace math
}  // namespace stan

#endif
