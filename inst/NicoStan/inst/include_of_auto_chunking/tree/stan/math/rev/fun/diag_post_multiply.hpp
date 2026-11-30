#ifndef STAN_MATH_REV_FUN_DIAG_POST_MULTIPLY_HPP
#define STAN_MATH_REV_FUN_DIAG_POST_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/diag_post_multiply.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the product of the matrix and a diagonal matrix formed from the vector
 * or row_vector.
 *
 * @tparam T1 type of the matrix
 * @tparam T2 type of the vector/row_vector
 * @param m1 input matrix
 * @param m2 input vector/row_vector
 *
 * @return product of the matrix and the diagonal matrix formed from the
 * vector or row_vector.
 */
template <typename T1, typename T2, require_matrix_t<T1>* = nullptr,
          require_vector_t<T2>* = nullptr,
          require_any_st_var<T1, T2>* = nullptr>
auto diag_post_multiply(const T1& m1, const T2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("diag_post_multiply",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(m1),
                                                                           ::nico::chunked_functions::elements_of_an_operand(m2)));
#endif

  check_size_match("diag_post_multiply", "m2.size()", m2.size(), "m1.cols()",
                   m1.cols());
  using inner_ret_type = decltype(value_of(m1) * value_of(m2).asDiagonal());
  using ret_type = return_var_matrix_t<inner_ret_type, T1, T2>;

  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_m1 = m1;
    arena_t<promote_scalar_t<var, T2>> arena_m2 = m2;
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (NicoStan, 25 Nov: the old fixed 32-row block with its whole-size result made in the call is removed, here
    ////  and in the two branches below. The result is itself a whole container, so a matrix of more than
    ////  min(50, chunk_size) elements is a named error during an evaluation, never Stan's whole-size body, his rules
    ////  B03 / G04; a call the engine takes (every_call_is_taken below) never reaches here. The copy of this file
    ////  before the edit is in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_m1.size()))) {
      throw std::domain_error(
          "auto-chunking: diag_post_multiply of a matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    arena_t<ret_type> ret(arena_m1.val() * arena_m2.val().asDiagonal());
    reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {
      arena_m2.adj() += arena_m1.val().cwiseProduct(ret.adj()).colwise().sum();
      arena_m1.adj() += ret.adj() * arena_m2.val().asDiagonal();
    });
    return ret_type(ret);
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_m1 = m1;
    arena_t<promote_scalar_t<double, T2>> arena_m2 = value_of(m2);
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_m1.size()))) {
      throw std::domain_error(
          "auto-chunking: diag_post_multiply of a matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    arena_t<ret_type> ret(arena_m1.val() * arena_m2.asDiagonal());
    reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {
      arena_m1.adj() += ret.adj() * arena_m2.val().asDiagonal();
    });
    return ret_type(ret);
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<double, T1>> arena_m1 = value_of(m1);
    arena_t<promote_scalar_t<var, T2>> arena_m2 = m2;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_m1.size()))) {
      throw std::domain_error(
          "auto-chunking: diag_post_multiply of a matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    arena_t<ret_type> ret(arena_m1 * arena_m2.val().asDiagonal());
    reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {
      arena_m2.adj() += arena_m1.val().cwiseProduct(ret.adj()).colwise().sum();
    });
    return ret_type(ret);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (chunk by chunk in its own file, functions/diag_post_multiply.hpp: a var_value result of more than
  ////  min(50, chunk_size) elements during an evaluation; its values and adjoints in the store of the evaluation made
  ////  once, the elements cut by the calculator; the result's type Stan's own body's; Stan's own check first)
  using nico_result_of_stans_body = std::decay_t<decltype(nico_body_of_the_call())>;
  if constexpr (is_var_matrix<nico_result_of_stans_body>::value
                && ::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<T1>::value
                && ::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<T2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m1.size()))) {
      check_size_match("diag_post_multiply", "m2.size()", m2.size(), "m1.cols()",
                       m1.cols());
      return ::nico::chunked_functions::diag_post_multiply_by_chunks<
          typename nico_result_of_stans_body::value_type>(m1, m2);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_post_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_post_multiply, false>(
          [](const auto&... nico_a) { return diag_post_multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return diag_post_multiply(nico_a...); }(m1, m2));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    //// (cut DM2: stanc's data matrix and data vectors, Eigen::Map of the plain types, as the plain ones)
                    && (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                    && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)) {
        const Eigen::Index R = m1.rows();
        const Eigen::Index C = m1.cols();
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
        const bool nico_dpost_held = nico_is_held(m1) || nico_is_held(m2);
        if (m2.size() == C && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_dpost_held)
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_dpost_held)
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
          using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
          bool m1_col_ready = true;
          if constexpr (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            m1_col_ready = reinterpret_cast<const mat_st_t&>(m1).nico_in_columns();
          }
          if (m1_col_ready) {
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
              if constexpr (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
                cj = stan::math::multiply(stan::math::col(m1, static_cast<int>(j + 1)), m2.coeff(j));
              } else {
                Eigen::Map<const Eigen::Matrix<double, -1, 1>> m1_col(m1.data() + j * R, R);
                cj = stan::math::multiply(m1_col, m2.coeff(j));
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if constexpr (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (m2.size() == C && R > 0 && C > 0
              && ::nico::auto_chunking::buffer_can_wait(C)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            if (reinterpret_cast<const mat_st_t&>(m1).nico_in_rows()) {
              //// (cut DM2b: a plain column is given by reference, never copied; C is past rows_are_cut here)
              auto m2_as_col = [&m2]() -> decltype(auto) {
                if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                  return stan::math::to_vector(m2);
                } else if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<double, 1, -1>>::value
                                     || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
                  return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(m2.data(), m2.size());
                } else {
                  return (m2);
                }
              };
              const auto& m2_col = m2_as_col();
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              out_st.nico_wait_in_rows(R, C);
              bool all_held = true;
              for (Eigen::Index i = 0; i < R; i++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri = stan::math::elt_multiply(
                    stan::math::to_vector(stan::math::row(m1, static_cast<int>(i + 1))),
                    m2_col);
                const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
                if (!ri_st.nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                const std::uintptr_t h = ri_st.nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_row(i, h);
              }
              if (all_held) {
                return out;
              }
            }
          }
        }
      }
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(m1)>, std::decay_t<decltype(m2)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("diag_post_multiply", std::max(ncf::elements_of_an_operand(m1), ncf::elements_of_an_operand(m2)));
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
