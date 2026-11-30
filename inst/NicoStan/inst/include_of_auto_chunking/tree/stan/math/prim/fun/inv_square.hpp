#ifndef STAN_MATH_PRIM_FUN_INV_SQUARE_HPP
#define STAN_MATH_PRIM_FUN_INV_SQUARE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct inv_square_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/functor/apply_vector_unary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif

namespace stan {
namespace math {

/**
 * Returns `1 / square(x)`.
 *
 * @tparam Container type of container
 * @param x container
 * @return `1 / square(x)` of each value in x.
 */
template <typename Container,
          require_not_container_st<std::is_arithmetic, Container>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              Container>* = nullptr>
inline auto inv_square(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own inv(square(x)) chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/inv_square.hpp)
  if constexpr (stan::is_eigen_col_vector<Container>::value && is_var<value_type_t<Container>>::value
                && std::is_same<std::decay_t<Container>, plain_type_t<Container>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<Container>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::inv_square_run_by_chunks>(x));
    }
  }
  //// (a var_value matrix bigger than min(50, chunk_size): Stan's own inv(square(x)), functions/inv_square.hpp, chunk
  ////  by chunk at the calculator's chunk size through the elementwise route, as rev/fun/acos.hpp; agent 043, 25 Nov)
  if constexpr (stan::is_var_matrix<Container>::value) {
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::inv_square_run_by_chunks>(x);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (#2, 25 Nov, #3's audit: no chunked route took the call, so Stan's whole body never runs on more than
    ////  min(50, chunk_size) elements during an evaluation; the stop fires only here, where stock's body would run)
    if constexpr (!stan::is_stan_scalar<Container>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_square", static_cast<long>(x.size()));
    }
#endif
  return inv(square(x));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_square>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_square, false>(
          [](const auto&... nico_a) { return inv_square(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_square(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<Container>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || reinterpret_cast<const Eigen::DenseStorage<value_type_t<Container>, -1, 1, -1, 0>&>(x).nico_holds_an_operation()) && ::nico::auto_chunking::more_than_one_chunk() && x.size() > 0
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return nico_plain_of_the_call(transpose(inv_square(to_vector(x))));
        }
      } else if constexpr (std::is_same<std::decay_t<Container>,
                                        std::vector<stan::math::var_value<double>>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && x.size() > 0
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(inv_square(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<Container>,
                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<Container>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(x);
        const Eigen::Index n_rows = x.rows();
        const Eigen::Index n_cols = x.cols();
        if (::nico::auto_chunking::more_than_one_chunk()
            && n_rows > 0 && n_cols > 0 && st.nico_in_rows()
            && ::nico::auto_chunking::buffer_can_wait(n_cols)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
          Eigen::Matrix<v_t, -1, 1> r0 = inv_square(to_vector(row(x, static_cast<size_t>(1))));
          if (reinterpret_cast<const col_st_t&>(r0).nico_holds_an_operation()) {
            Eigen::Matrix<v_t, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(n_rows, n_cols);
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(r0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_row(0, h0);
            bool all_held = true;
            for (Eigen::Index i = 1; i < n_rows; i++) {
              Eigen::Matrix<v_t, -1, 1> ri = inv_square(to_vector(row(x, static_cast<size_t>(i + 1))));
              if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held) {
              return out;
            }
          }
        } else if (::nico::auto_chunking::more_than_one_chunk()
                   && n_rows > 0 && n_cols > 0 && !st.nico_in_rows() && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) || st.nico_in_columns())
                   && ::nico::auto_chunking::buffer_can_wait(n_rows)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
          Eigen::Matrix<v_t, -1, 1> c0 = inv_square(col(x, static_cast<size_t>(1)));
          if (reinterpret_cast<const col_st_t&>(c0).nico_holds_an_operation()) {
            Eigen::Matrix<v_t, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(n_rows, n_cols);
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(c0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_column(0, h0);
            bool all_held = true;
            for (Eigen::Index j = 1; j < n_cols; j++) {
              Eigen::Matrix<v_t, -1, 1> cj = inv_square(col(x, static_cast<size_t>(j + 1)));
              if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(cj).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held) {
              return out;
            }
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

/**
 * Version of inv_square() that accepts Eigen Matrix/Array objects or
 * expressions.
 *
 * @tparam T Type of x
 * @param x Eigen Matrix/Array or expression
 * @return 1 / the square of each value in x.
 */
template <typename Container,
          require_container_st<std::is_arithmetic, Container>* = nullptr>
inline auto inv_square(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (#2, 25 Nov, #3's check: the same stop as the first overload, before stock's whole body)
    if constexpr (!stan::is_stan_scalar<Container>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_square", static_cast<long>(x.size()));
    }
#endif
  return apply_vector_unary<Container>::apply(
      x, [](const auto& v) { return v.array().square().inverse(); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_square>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_square, false>(
          [](const auto&... nico_a) { return inv_square(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_square(nico_a...); }(x));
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
