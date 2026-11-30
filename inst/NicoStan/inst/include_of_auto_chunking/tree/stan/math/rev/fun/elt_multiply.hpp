#ifndef STAN_MATH_REV_FUN_ELT_MULTIPLY_HPP
#define STAN_MATH_REV_FUN_ELT_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_multiply_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/eval.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the elementwise multiplication of the specified
 * matrices.
 *
 * @tparam Mat1 type of the first matrix or expression
 * @tparam Mat2 type of the second matrix or expression
 *
 * @param m1 First matrix or expression
 * @param m2 Second matrix or expression
 * @return Elementwise product of matrices.
 */
template <typename Mat1, typename Mat2,
          require_all_matrix_t<Mat1, Mat2>* = nullptr,
          require_any_rev_matrix_t<Mat1, Mat2>* = nullptr>
auto elt_multiply(const Mat1& m1, const Mat2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a pair of columns with more than min(50, chunk_size) rows, read by chunks: Stan's own elt_multiply chunk by
  ////  chunk on the pair route, functions/elt_multiply_declared.hpp, as rev/fun/owens_t.hpp:55-63)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Mat1, Mat2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(m1, m2)) {
      check_matching_dims("elt_multiply", "m1", m1, "m2", m2);
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::elt_multiply_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Mat1, Mat2>>(m1, m2);
    }
  }
  //// (a matrix of vars the engine holds in columns or rows, with another such matrix or a plain or Map matrix of
  ////  numbers: Stan's own elt_multiply chunk by chunk through the held reader and the var_value pair route,
  ////  functions/elementwise_function_run_by_chunks.hpp; the result held over two stores, the plain matrix of vars this
  ////  call's every_call branch returns)
  //// (cut EM5: never with a var_value operand, whose stock body returns a var_value, not the plain matrix of vars
  ////  this route returns)
  if constexpr ((std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                 || std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value)
                && !stan::is_var_matrix<std::decay_t<Mat1>>::value
                && !stan::is_var_matrix<std::decay_t<Mat2>>::value
                && std::is_same<::nico::chunked_var::plain_result_of_every_call_t<
                                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>,
                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>, decltype(m1), decltype(m2)>::value) {
    if (::nico::chunked_functions::held_matrix_pair_runs_by_chunks(m1, m2)) {
      return ::nico::chunked_functions::held_matrix_elementwise_of_a_pair_by_chunks<
          Eigen::Matrix<stan::math::var_value<double>, -1, -1>,
          ::nico::chunked_functions::elt_multiply_run_by_chunks>("elt_multiply", m1, m2);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  check_matching_dims("elt_multiply", "m1", m1, "m2", m2);
  using inner_ret_type = decltype(value_of(m1).cwiseProduct(value_of(m2)));
  using ret_type = return_var_matrix_t<inner_ret_type, Mat1, Mat2>;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (var_value matrices: chunk by chunk in its own file, functions/elt_multiply.hpp)
  if constexpr (::nico::chunked_functions::elementwise_of_var_values_takes<Mat1, Mat2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m2.size()))) {
      return ret_type(::nico::chunked_functions::elt_multiply_of_var_values<plain_type_t<inner_ret_type>>(m1, m2));
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("elt_multiply", ::nico::chunked_functions::elements_of_an_operand(m2));
#endif
  if (!is_constant<Mat1>::value && !is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_m1 = m1;
    arena_t<promote_scalar_t<var, Mat2>> arena_m2 = m2;
    arena_t<ret_type> ret(arena_m1.val().cwiseProduct(arena_m2.val()));
    reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {
      for (Eigen::Index j = 0; j < arena_m2.cols(); ++j) {
        for (Eigen::Index i = 0; i < arena_m2.rows(); ++i) {
          const auto ret_adj = ret.adj().coeffRef(i, j);
          arena_m1.adj().coeffRef(i, j) += arena_m2.val().coeff(i, j) * ret_adj;
          arena_m2.adj().coeffRef(i, j) += arena_m1.val().coeff(i, j) * ret_adj;
        }
      }
    });
    return ret_type(ret);
  } else if (!is_constant<Mat1>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_m1 = m1;
    arena_t<promote_scalar_t<double, Mat2>> arena_m2 = value_of(m2);
    arena_t<ret_type> ret(arena_m1.val().cwiseProduct(arena_m2));
    reverse_pass_callback([ret, arena_m1, arena_m2]() mutable {
      arena_m1.adj().array() += arena_m2.array() * ret.adj().array();
    });
    return ret_type(ret);
  } else if (!is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<double, Mat1>> arena_m1 = value_of(m1);
    arena_t<promote_scalar_t<var, Mat2>> arena_m2 = m2;
    arena_t<ret_type> ret(arena_m1.cwiseProduct(arena_m2.val()));
    reverse_pass_callback([ret, arena_m2, arena_m1]() mutable {
      arena_m2.adj().array() += arena_m1.array() * ret.adj().array();
    });
    return ret_type(ret);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply, false>(
          [](const auto&... nico_a) { return elt_multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return elt_multiply(nico_a...); }(m1, m2));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    //// (cut EM3: stanc's data row, Eigen::Map<Eigen::Matrix<double, 1, -1>>, as the plain one; read by v.data())
                    && (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)
                    && (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)) {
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
        if (m1.cols() == m2.cols() && m1.cols() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m1.cols())) || nico_is_held(m1) || nico_is_held(m2))
            && ::nico::auto_chunking::buffer_can_wait(m1.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m1.cols()))) {
          auto as_col = [](const auto& v) {
            if constexpr (std::is_same<std::decay_t<decltype(v)>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(v);
            } else {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), v.size());
            }
          };
          return stan::math::transpose(stan::math::elt_multiply(as_col(m1), as_col(m2)));
        }
      } else if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                           //// (cut EM3: stanc's data matrix, Eigen::Map<Eigen::Matrix<double, -1, -1>>, as the plain one;
                           ////  read a column at a time by m.data() + j R, contiguous and column-major)
                           && (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                               || std::is_same<std::decay_t<Mat1>, Eigen::Matrix<double, -1, -1>>::value
                               || std::is_same<std::decay_t<Mat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                           && (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                               || std::is_same<std::decay_t<Mat2>, Eigen::Matrix<double, -1, -1>>::value
                               || std::is_same<std::decay_t<Mat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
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
        const bool any_held = nico_is_held(m1) || nico_is_held(m2);
        if (R == m2.rows() && C == m2.cols() && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || any_held)
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || any_held)
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
          using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
          bool ready = true;
          if constexpr (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            ready = ready && reinterpret_cast<const mat_st_t&>(m1).nico_in_columns();
          }
          if constexpr (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            ready = ready && reinterpret_cast<const mat_st_t&>(m2).nico_in_columns();
          }
          if (ready) {
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto col_of = [R, j](const auto& m) {
                if constexpr (std::is_same<std::decay_t<decltype(m)>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
                  return stan::math::col(m, static_cast<int>(j + 1));
                } else {
                  return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(m.data() + j * R, R);
                }
              };
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj = stan::math::elt_multiply(col_of(m1), col_of(m2));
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
        if constexpr (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                      && std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (R == m2.rows() && C == m2.cols() && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || any_held) && C > 0
              && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || any_held)
              && ::nico::auto_chunking::buffer_can_wait(C)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            if (reinterpret_cast<const mat_st_t&>(m1).nico_in_rows()
                && reinterpret_cast<const mat_st_t&>(m2).nico_in_rows()) {
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              out_st.nico_wait_in_rows(R, C);
              bool all_held = true;
              for (Eigen::Index i = 0; i < R; i++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri = stan::math::elt_multiply(
                    stan::math::to_vector(stan::math::row(m1, static_cast<int>(i + 1))),
                    stan::math::to_vector(stan::math::row(m2, static_cast<int>(i + 1))));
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
