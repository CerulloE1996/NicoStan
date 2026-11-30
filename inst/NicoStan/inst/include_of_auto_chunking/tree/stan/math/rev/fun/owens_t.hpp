#ifndef STAN_MATH_REV_FUN_OWENS_T_HPP
#define STAN_MATH_REV_FUN_OWENS_T_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct owens_t_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/erf.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/eval.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * The Owen's T function of h and a.
 *
 * Used to compute the cumulative density function for the skew normal
 * distribution.
 *
 * @tparam Var1 A scalar or Eigen type whose `scalar_type` is an var.
 * @tparam Var2 A scalar or Eigen type whose `scalar_type` is an var.
 * @param h var parameter.
 * @param a var parameter.
 * @return The Owen's T function.
 */
template <typename Var1, typename Var2,
          require_all_st_var<Var1, Var2>* = nullptr,
          require_all_not_std_vector_t<Var1, Var2>* = nullptr>
inline auto owens_t(const Var1& h, const Var2& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own owens_t chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/owens_t.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Var1, Var2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(h, a)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::owens_t_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Var1, Var2>>(h, a);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size) with a var_value matrix, a column of vars or a var: Stan's own
  ////  owens_t, functions/owens_t.hpp, chunk by chunk at the calculator's chunk size through the elementwise route of a
  ////  pair (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store of the
  ////  evaluation, before any whole arena copy of the operands; the old fixed 32-element block with its whole arena
  ////  results is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<Var1>::value || is_var_matrix<Var2>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(h, a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::owens_t_run_by_chunks>(h, a);
    }
  }
  //// (operands bigger than min(50, chunk_size) which no route takes: stop naming the call, never Stan's whole-size body
  ////  during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(
          stan::math::size(h) > stan::math::size(a) ? stan::math::size(h) : stan::math::size(a)))) {
    throw std::domain_error(
        "auto-chunking: owens_t of operands bigger than min(50, chunk_size) that no route takes cannot run by chunks "
        "yet");
  }
#endif
  auto h_arena = to_arena(h);
  auto a_arena = to_arena(a);
  using return_type
      = return_var_matrix_t<decltype(owens_t(h_arena.val(), a_arena.val())),
                            Var1, Var2>;
  arena_t<return_type> ret = owens_t(h_arena.val(), a_arena.val());
  reverse_pass_callback([h_arena, a_arena, ret]() mutable {
    const auto& h_val = as_value_array_or_scalar(h_arena);
    const auto& a_val = as_value_array_or_scalar(a_arena);
    const auto neg_h_sq_div_2 = stan::math::eval(-square(h_val) * 0.5);
    const auto one_p_a_sq = stan::math::eval(1.0 + square(a_val));
    as_array_or_scalar(h_arena).adj() += possibly_sum<is_stan_scalar<Var1>>(
        as_array_or_scalar(ret.adj()) * erf(a_val * h_val * INV_SQRT_TWO)
        * exp(neg_h_sq_div_2) * INV_SQRT_TWO_PI * -0.5);
    as_array_or_scalar(a_arena).adj() += possibly_sum<is_stan_scalar<Var2>>(
        as_array_or_scalar(ret.adj()) * exp(neg_h_sq_div_2 * one_p_a_sq)
        / (one_p_a_sq * TWO_PI));
  });
  return return_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(h), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t>(h, a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t, false>(
          [](const auto&... nico_a) { return owens_t(nico_a...); }, h, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(h), decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return owens_t(nico_a...); }(h, a));
    } else {
      using d1_t = std::decay_t<decltype(h)>;
      using d2_t = std::decay_t<decltype(a)>;
      using v_t = stan::math::var_value<double>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 1>;
      auto nico_held_arg = [](const auto& x) -> bool {
        using X = std::decay_t<decltype(x)>;
        if constexpr (std::is_same<X, rv_t>::value) {
          const auto& st = reinterpret_cast<const row_st_t&>(x);
          return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else if constexpr (std::is_same<X, mat_t>::value) {
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          return st.nico_in_columns() || st.nico_in_rows();
        } else {
          return false;
        }
      };
      const bool nico_any_held = nico_held_arg(h) || nico_held_arg(a);
      if constexpr (rv1 && rv2) {
        if (h.size() == a.size() && h.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(h.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(h.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(h.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), stan::math::to_vector(a));
          else if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), dvec_map_t(a.data(), a.size()));
          else res = stan::math::owens_t(dvec_map_t(h.data(), h.size()), stan::math::to_vector(a));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (rv1 && s2) {
        if (h.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(h.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(h.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(h.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), a);
          else res = stan::math::owens_t(dvec_map_t(h.data(), h.size()), a);
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (s1 && rv2) {
        if (a.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(a.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
          vec_t res;
          if constexpr (std::is_same<d2_t, rv_t>::value) res = stan::math::owens_t(h, stan::math::to_vector(a));
          else res = stan::math::owens_t(h, dvec_map_t(a.data(), a.size()));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (m1 && (m2 || s2)) {
        const Eigen::Index R = h.rows();
        const Eigen::Index C = h.cols();
        bool dims_ok = true;
        if constexpr (m2) dims_ok = (a.rows() == R && a.cols() == C);
        if (dims_ok && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(h).nico_in_columns();
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::col(h, static_cast<size_t>(j + 1));
                else return dvec_map_t(h.data() + j * R, R);
              };
              vec_t cj;
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(a, static_cast<size_t>(j + 1));
                  else return dvec_map_t(a.data() + j * R, R);
                };
                cj = stan::math::owens_t(get_c1(), get_c2());
              } else {
                cj = stan::math::owens_t(get_c1(), a);
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (dims_ok && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(h).nico_in_rows();
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
          if (w_ok) {
            auto prep_wide = [&](const auto& m_in, mat_t& buf) {
              if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                buf = stan::math::add(buf, m_in);
              }
            };
            mat_t h_wbuf, a_wbuf;
            prep_wide(h, h_wbuf);
            if constexpr (m2) prep_wide(a, a_wbuf);
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::to_vector(stan::math::row(h, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(h_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri;
              if constexpr (m2) {
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(a, static_cast<size_t>(i + 1)));
                  else return stan::math::to_vector(stan::math::row(a_wbuf, static_cast<size_t>(i + 1)));
                };
                ri = stan::math::owens_t(get_r1(), get_r2());
              } else {
                ri = stan::math::owens_t(get_r1(), a);
              }
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      } else if constexpr (s1 && m2) {
        const Eigen::Index R = a.rows();
        const Eigen::Index C = a.cols();
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = reinterpret_cast<const mat_st_t&>(a).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(a, static_cast<size_t>(j + 1));
                else return dvec_map_t(a.data() + j * R, R);
              };
              vec_t cj = stan::math::owens_t(h, get_c2());
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
          if (w_ok) {
            mat_t a_wbuf;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(a_wbuf, v_t(0.0), R, C);
              a_wbuf = stan::math::add(a_wbuf, a);
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(a, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(a_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri = stan::math::owens_t(h, get_r2());
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(h)>, std::decay_t<decltype(a)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("owens_t", std::max(ncf::elements_of_an_operand(h), ncf::elements_of_an_operand(a)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The Owen's T function of h and a.
 *
 * Used to compute the cumulative density function for the skew normal
 * distribution.
 *
 * @tparam Var A scalar or Eigen type whose `scalar_type` is an var.
 * @tparam Arith A scalar or Eigen type with an inner arirthmetic scalar value.
 * @param h var parameter.
 * @param a double parameter.
 * @return The Owen's T function.
 */
template <typename Var, typename Arith, require_st_arithmetic<Arith>* = nullptr,
          require_all_not_std_vector_t<Var, Arith>* = nullptr,
          require_st_var<Var>* = nullptr>
inline auto owens_t(const Var& h, const Arith& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own owens_t chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/owens_t.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Var, Arith>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(h, a)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::owens_t_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Var, Arith>>(h, a);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size) with numbers, or a var with a matrix of numbers bigger than
  ////  that is left to the column route above: Stan's own owens_t, functions/owens_t.hpp, chunk by chunk at the
  ////  calculator's chunk size through the elementwise route of a pair (functions/elementwise_function_run_by_chunks.hpp),
  ////  the result's values and adjoints in the store of the evaluation, before any whole arena copy; the old fixed
  ////  32-element block with its whole arena results is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<Var>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(h, a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::owens_t_run_by_chunks>(h, a);
    }
  }
  //// (operands bigger than min(50, chunk_size) which no route takes: stop naming the call, never Stan's whole-size body
  ////  during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(
          stan::math::size(h) > stan::math::size(a) ? stan::math::size(h) : stan::math::size(a)))) {
    throw std::domain_error(
        "auto-chunking: owens_t of operands bigger than min(50, chunk_size) that no route takes cannot run by chunks "
        "yet");
  }
#endif
  auto h_arena = to_arena(h);
  auto a_arena = to_arena(a);
  using return_type
      = return_var_matrix_t<decltype(owens_t(h_arena.val(), a_arena)), Var,
                            Arith>;
  arena_t<return_type> ret = owens_t(h_arena.val(), a_arena);
  reverse_pass_callback([h_arena, a_arena, ret]() mutable {
    const auto& h_val = as_value_array_or_scalar(h_arena);
    as_array_or_scalar(h_arena).adj() += possibly_sum<is_stan_scalar<Var>>(
        as_array_or_scalar(ret.adj())
        * erf(as_array_or_scalar(a_arena) * h_val * INV_SQRT_TWO)
        * exp(-square(h_val) * 0.5) * INV_SQRT_TWO_PI * -0.5);
  });
  return return_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(h), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t>(h, a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t, false>(
          [](const auto&... nico_a) { return owens_t(nico_a...); }, h, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(h), decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return owens_t(nico_a...); }(h, a));
    } else {
      using d1_t = std::decay_t<decltype(h)>;
      using d2_t = std::decay_t<decltype(a)>;
      using v_t = stan::math::var_value<double>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 1>;
      auto nico_held_arg = [](const auto& x) -> bool {
        using X = std::decay_t<decltype(x)>;
        if constexpr (std::is_same<X, rv_t>::value) {
          const auto& st = reinterpret_cast<const row_st_t&>(x);
          return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else if constexpr (std::is_same<X, mat_t>::value) {
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          return st.nico_in_columns() || st.nico_in_rows();
        } else {
          return false;
        }
      };
      const bool nico_any_held = nico_held_arg(h) || nico_held_arg(a);
      if constexpr (rv1 && rv2) {
        if (h.size() == a.size() && h.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(h.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(h.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(h.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), stan::math::to_vector(a));
          else if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), dvec_map_t(a.data(), a.size()));
          else res = stan::math::owens_t(dvec_map_t(h.data(), h.size()), stan::math::to_vector(a));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (rv1 && s2) {
        if (h.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(h.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(h.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(h.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), a);
          else res = stan::math::owens_t(dvec_map_t(h.data(), h.size()), a);
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (s1 && rv2) {
        if (a.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(a.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
          vec_t res;
          if constexpr (std::is_same<d2_t, rv_t>::value) res = stan::math::owens_t(h, stan::math::to_vector(a));
          else res = stan::math::owens_t(h, dvec_map_t(a.data(), a.size()));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (m1 && (m2 || s2)) {
        const Eigen::Index R = h.rows();
        const Eigen::Index C = h.cols();
        bool dims_ok = true;
        if constexpr (m2) dims_ok = (a.rows() == R && a.cols() == C);
        if (dims_ok && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(h).nico_in_columns();
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::col(h, static_cast<size_t>(j + 1));
                else return dvec_map_t(h.data() + j * R, R);
              };
              vec_t cj;
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(a, static_cast<size_t>(j + 1));
                  else return dvec_map_t(a.data() + j * R, R);
                };
                cj = stan::math::owens_t(get_c1(), get_c2());
              } else {
                cj = stan::math::owens_t(get_c1(), a);
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (dims_ok && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(h).nico_in_rows();
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
          if (w_ok) {
            auto prep_wide = [&](const auto& m_in, mat_t& buf) {
              if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                buf = stan::math::add(buf, m_in);
              }
            };
            mat_t h_wbuf, a_wbuf;
            prep_wide(h, h_wbuf);
            if constexpr (m2) prep_wide(a, a_wbuf);
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::to_vector(stan::math::row(h, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(h_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri;
              if constexpr (m2) {
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(a, static_cast<size_t>(i + 1)));
                  else return stan::math::to_vector(stan::math::row(a_wbuf, static_cast<size_t>(i + 1)));
                };
                ri = stan::math::owens_t(get_r1(), get_r2());
              } else {
                ri = stan::math::owens_t(get_r1(), a);
              }
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      } else if constexpr (s1 && m2) {
        const Eigen::Index R = a.rows();
        const Eigen::Index C = a.cols();
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = reinterpret_cast<const mat_st_t&>(a).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(a, static_cast<size_t>(j + 1));
                else return dvec_map_t(a.data() + j * R, R);
              };
              vec_t cj = stan::math::owens_t(h, get_c2());
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
          if (w_ok) {
            mat_t a_wbuf;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(a_wbuf, v_t(0.0), R, C);
              a_wbuf = stan::math::add(a_wbuf, a);
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(a, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(a_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri = stan::math::owens_t(h, get_r2());
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(h)>, std::decay_t<decltype(a)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("owens_t", std::max(ncf::elements_of_an_operand(h), ncf::elements_of_an_operand(a)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The Owen's T function of h and a.
 *
 * Used to compute the cumulative density function for the skew normal
 * distribution.
 *
 * @tparam Var A scalar or Eigen type whose `scalar_type` is an var.
 * @tparam Arith A scalar or Eigen type with an inner arithmetic scalar value.
 * @param h double parameter.
 * @param a var parameter.
 * @return The Owen's T function.
 */
template <typename Arith, typename Var, require_st_arithmetic<Arith>* = nullptr,
          require_all_not_std_vector_t<Var, Arith>* = nullptr,
          require_st_var<Var>* = nullptr>
inline auto owens_t(const Arith& h, const Var& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own owens_t chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/owens_t.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Arith, Var>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(h, a)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::owens_t_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Arith, Var>>(h, a);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (numbers with a var_value matrix bigger than min(50, chunk_size): Stan's own owens_t, functions/owens_t.hpp, chunk
  ////  by chunk at the calculator's chunk size through the elementwise route of a pair
  ////  (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store of the
  ////  evaluation, before any whole arena copy; the old fixed 32-element block with its whole arena results is gone
  ////  (25 Nov), copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<Var>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(h, a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::owens_t_run_by_chunks>(h, a);
    }
  }
  //// (operands bigger than min(50, chunk_size) which no route takes: stop naming the call, never Stan's whole-size body
  ////  during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(
          stan::math::size(h) > stan::math::size(a) ? stan::math::size(h) : stan::math::size(a)))) {
    throw std::domain_error(
        "auto-chunking: owens_t of operands bigger than min(50, chunk_size) that no route takes cannot run by chunks "
        "yet");
  }
#endif
  auto h_arena = to_arena(h);
  auto a_arena = to_arena(a);
  using return_type
      = return_var_matrix_t<decltype(owens_t(h_arena, a_arena.val())), Var,
                            Arith>;
  arena_t<return_type> ret = owens_t(h_arena, a_arena.val());
  reverse_pass_callback([h_arena, a_arena, ret]() mutable {
    const auto one_p_a_sq
        = eval(1.0 + square(as_value_array_or_scalar(a_arena)));
    as_array_or_scalar(a_arena).adj() += possibly_sum<is_stan_scalar<Var>>(
        as_array_or_scalar(ret.adj())
        * exp(-0.5 * square(as_array_or_scalar(h_arena)) * one_p_a_sq)
        / (one_p_a_sq * TWO_PI));
  });
  return return_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(h), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t>(h, a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t, false>(
          [](const auto&... nico_a) { return owens_t(nico_a...); }, h, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(h), decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return owens_t(nico_a...); }(h, a));
    } else {
      using d1_t = std::decay_t<decltype(h)>;
      using d2_t = std::decay_t<decltype(a)>;
      using v_t = stan::math::var_value<double>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 1>;
      auto nico_held_arg = [](const auto& x) -> bool {
        using X = std::decay_t<decltype(x)>;
        if constexpr (std::is_same<X, rv_t>::value) {
          const auto& st = reinterpret_cast<const row_st_t&>(x);
          return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else if constexpr (std::is_same<X, mat_t>::value) {
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          return st.nico_in_columns() || st.nico_in_rows();
        } else {
          return false;
        }
      };
      const bool nico_any_held = nico_held_arg(h) || nico_held_arg(a);
      if constexpr (rv1 && rv2) {
        if (h.size() == a.size() && h.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(h.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(h.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(h.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), stan::math::to_vector(a));
          else if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), dvec_map_t(a.data(), a.size()));
          else res = stan::math::owens_t(dvec_map_t(h.data(), h.size()), stan::math::to_vector(a));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (rv1 && s2) {
        if (h.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(h.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(h.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(h.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::owens_t(stan::math::to_vector(h), a);
          else res = stan::math::owens_t(dvec_map_t(h.data(), h.size()), a);
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (s1 && rv2) {
        if (a.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(a.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
          vec_t res;
          if constexpr (std::is_same<d2_t, rv_t>::value) res = stan::math::owens_t(h, stan::math::to_vector(a));
          else res = stan::math::owens_t(h, dvec_map_t(a.data(), a.size()));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (m1 && (m2 || s2)) {
        const Eigen::Index R = h.rows();
        const Eigen::Index C = h.cols();
        bool dims_ok = true;
        if constexpr (m2) dims_ok = (a.rows() == R && a.cols() == C);
        if (dims_ok && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(h).nico_in_columns();
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::col(h, static_cast<size_t>(j + 1));
                else return dvec_map_t(h.data() + j * R, R);
              };
              vec_t cj;
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(a, static_cast<size_t>(j + 1));
                  else return dvec_map_t(a.data() + j * R, R);
                };
                cj = stan::math::owens_t(get_c1(), get_c2());
              } else {
                cj = stan::math::owens_t(get_c1(), a);
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (dims_ok && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(h).nico_in_rows();
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
          if (w_ok) {
            auto prep_wide = [&](const auto& m_in, mat_t& buf) {
              if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                buf = stan::math::add(buf, m_in);
              }
            };
            mat_t h_wbuf, a_wbuf;
            prep_wide(h, h_wbuf);
            if constexpr (m2) prep_wide(a, a_wbuf);
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::to_vector(stan::math::row(h, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(h_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri;
              if constexpr (m2) {
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(a, static_cast<size_t>(i + 1)));
                  else return stan::math::to_vector(stan::math::row(a_wbuf, static_cast<size_t>(i + 1)));
                };
                ri = stan::math::owens_t(get_r1(), get_r2());
              } else {
                ri = stan::math::owens_t(get_r1(), a);
              }
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      } else if constexpr (s1 && m2) {
        const Eigen::Index R = a.rows();
        const Eigen::Index C = a.cols();
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = reinterpret_cast<const mat_st_t&>(a).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(a, static_cast<size_t>(j + 1));
                else return dvec_map_t(a.data() + j * R, R);
              };
              vec_t cj = stan::math::owens_t(h, get_c2());
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
          if (w_ok) {
            mat_t a_wbuf;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(a_wbuf, v_t(0.0), R, C);
              a_wbuf = stan::math::add(a_wbuf, a);
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(a, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(a_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri = stan::math::owens_t(h, get_r2());
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(h)>, std::decay_t<decltype(a)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("owens_t", std::max(ncf::elements_of_an_operand(h), ncf::elements_of_an_operand(a)));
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
