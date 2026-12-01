#ifndef STAN_MATH_REV_FUN_COLUMNS_DOT_PRODUCT_HPP
#define STAN_MATH_REV_FUN_COLUMNS_DOT_PRODUCT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/columns_dot_product_declared.hpp>
#include <stdexcept>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>

#include <type_traits>

namespace stan {
namespace math {

/**
 * Returns the dot product of columns of the specified matrices.
 *
 * @tparam Mat1 type of the first matrix (must be derived from \c
 * Eigen::MatrixBase)
 * @tparam Mat2 type of the second matrix (must be derived from \c
 * Eigen::MatrixBase)
 *
 * @param v1 Matrix of first vectors.
 * @param v2 Matrix of second vectors.
 * @return Dot product of the vectors.
 * @throw std::domain_error If the vectors are not the same
 * size or if they are both not vector dimensioned.
 */
template <typename Mat1, typename Mat2,
          require_all_eigen_t<Mat1, Mat2>* = nullptr,
          require_any_eigen_vt<is_var, Mat1, Mat2>* = nullptr>
inline Eigen::Matrix<return_type_t<Mat1, Mat2>, 1, Mat1::ColsAtCompileTime>
columns_dot_product(const Mat1& v1, const Mat2& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<Mat1, Mat2>, 1, Mat1::ColsAtCompileTime> {
#endif

  check_matching_sizes("dot_product", "v1", v1, "v2", v2);
  Eigen::Matrix<var, 1, Mat1::ColsAtCompileTime> ret(1, v1.cols());
  for (size_type j = 0; j < v1.cols(); ++j) {
    ret.coeffRef(j) = dot_product(v1.col(j), v2.col(j));
  }
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (agent 029, 25 Nov: plain matrices of more than min(50, chunk_size) elements whose result row, C, is no bigger
  ////  than min(50, chunk_size): chunk by chunk, functions/columns_dot_product.hpp, after Stan's own size check; the
  ////  old routes below are kept)
  if constexpr (::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<Mat1>::value
                && ::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<Mat2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))
        && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.cols()))) {
      check_matching_sizes("dot_product", "v1", v1, "v2", v2);
      return ::nico::chunked_functions::columns_dot_product_of_plain_matrices_by_chunks<
          Eigen::Matrix<return_type_t<Mat1, Mat2>, 1, Mat1::ColsAtCompileTime>>(v1, v2);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_product>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_product, false>(
          [](const auto&... nico_a) { return columns_dot_product(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return columns_dot_product(nico_a...); }(v1, v2));
    } else {
      //// (cut CD1: stanc's data matrix, Eigen::Map<Eigen::Matrix<double, -1, -1>>, as the plain one; read by m.data() + j R)
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    && (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                    && (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
        const Eigen::Index R = v1.rows();
        const Eigen::Index C = v1.cols();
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
        const bool any_held = nico_is_held(v1) || nico_is_held(v2);
        if (R == v2.rows() && C == v2.cols() && R > 0 && C > 0) {
          if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || any_held) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            bool ready = true;
            if constexpr (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
              ready = ready && reinterpret_cast<const mat_st_t&>(v1).nico_in_columns();
            }
            if constexpr (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
              ready = ready && reinterpret_cast<const mat_st_t&>(v2).nico_in_columns();
            }
            if (ready) {
              auto col_of = [R](const auto& m, Eigen::Index j) {
                using M = std::decay_t<decltype(m)>;
                if constexpr (std::is_same<M, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
                  return stan::math::col(m, static_cast<int>(j + 1));
                } else {
                  return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(m.data() + j * R, R);
                }
              };
              Eigen::Matrix<stan::math::var_value<double>, 1, -1> ret(1, C);
              for (Eigen::Index j = 0; j < C; j++) {
                ret.coeffRef(j) = stan::math::dot_product(col_of(v1, j), col_of(v2, j));
              }
              return ret;
            }
          }
          if ((!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || any_held) && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            using v_t = stan::math::var_value<double>;
            using mat_t = Eigen::Matrix<v_t, -1, -1>;
            using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
            bool w_ok = true;
            if constexpr (std::is_same<std::decay_t<Mat1>, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(v1).nico_in_rows();
            if constexpr (std::is_same<std::decay_t<Mat2>, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(v2).nico_in_rows();
            if (w_ok) {
              auto prep_wide = [&](const auto& m_in, mat_t& buf) {
                if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                  buf = stan::math::add(buf, m_in);
                }
              };
              mat_t v1_wbuf, v2_wbuf;
              prep_wide(v1, v1_wbuf);
              prep_wide(v2, v2_wbuf);
              auto row_of = [&](const auto& m_in, const mat_t& buf, Eigen::Index i) {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return stan::math::to_vector(stan::math::row(m_in, static_cast<int>(i + 1)));
                } else {
                  return stan::math::to_vector(stan::math::row(buf, static_cast<int>(i + 1)));
                }
              };
              Eigen::Matrix<v_t, -1, 1> acc = stan::math::elt_multiply(row_of(v1, v1_wbuf, 0), row_of(v2, v2_wbuf, 0));
              for (Eigen::Index i = 1; i < R; i++) {
                acc = stan::math::add(acc, stan::math::elt_multiply(row_of(v1, v1_wbuf, i), row_of(v2, v2_wbuf, i)));
              }
              return stan::math::transpose(acc);
            }
          }
        }
      //// (cut CD1: stanc's data column Map, as the plain one, to dot_product)
      } else if constexpr ((std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                            || std::is_same<std::decay_t<Mat1>, Eigen::Matrix<double, -1, 1>>::value
                            || std::is_same<std::decay_t<Mat1>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value)
                           && (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                               || std::is_same<std::decay_t<Mat2>, Eigen::Matrix<double, -1, 1>>::value
                               || std::is_same<std::decay_t<Mat2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value)) {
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
        if (v1.rows() == v2.rows() && v1.rows() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.rows())) || nico_is_held(v1) || nico_is_held(v2))
            && ::nico::auto_chunking::buffer_can_wait(v1.rows())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v1.rows()))) {
          nico_plain_of_the_call res(1, 1);
          res.coeffRef(0) = stan::math::dot_product(v1, v2);
          return res;
        }
      //// (cut CD1: stanc's data row Map, as the plain one; as_col reads its .data() as a const column Map)
      } else if constexpr ((std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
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
        if (v1.cols() == v2.cols() && v1.cols() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.cols())) || nico_is_held(v1) || nico_is_held(v2))
            && ::nico::auto_chunking::buffer_can_wait(v1.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v1.cols()))) {
          auto as_col = [](const auto& v) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(v);
            } else {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), v.size());
            }
          };
          return stan::math::transpose(stan::math::elt_multiply(as_col(v1), as_col(v2)));
        }
      }
      //// (cut CDP2: plain matrices no branch above took (a parameter, a local matrix of vars) with more than
      ////  min(48, chunk_size - 1) columns: the var_value route, functions/columns_dot_product.hpp, nodes into the store
      ////  chunk by chunk, the result a row held over the two stores; stock's own check first)
      //// (cut CDP2 b: the const Map too, 849593e4's catch on MSV1)
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    && (std::is_same<std::decay_t<Mat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                        || std::is_same<std::decay_t<Mat1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                    && (std::is_same<std::decay_t<Mat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                        || std::is_same<std::decay_t<Mat2>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)) {
        if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))) {
          check_matching_sizes("dot_product", "v1", v1, "v2", v2);
          return ::nico::chunked_functions::columns_dot_product_by_chunks<nico_plain_of_the_call>(v1, v2);
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("columns_dot_product", static_cast<long>(v1.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the dot product of columns of the specified matrices.
 *
 * This overload is used when at least one of Mat1 and Mat2 is
 * a `var_value<T>` where `T` inherits from `EigenBase`. The other
 * argument can be another `var_value` or a type that inherits from
 * `EigenBase`.
 *
 * @tparam Mat1 type of the first matrix
 * @tparam Mat2 type of the second matrix
 *
 * @param v1 Matrix of first vectors.
 * @param v2 Matrix of second vectors.
 * @return Dot product of the vectors.
 * @throw std::domain_error If the vectors are not the same
 * size or if they are both not vector dimensioned.
 */
template <typename Mat1, typename Mat2,
          require_all_matrix_t<Mat1, Mat2>* = nullptr,
          require_any_var_matrix_t<Mat1, Mat2>* = nullptr>
inline auto columns_dot_product(const Mat1& v1, const Mat2& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): the stop first, before stock's arena copies of v1 and v2)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "columns_dot_product", static_cast<long>(v1.size() > v2.size() ? v1.size() : v2.size()));
#endif

  check_matching_sizes("columns_dot_product", "v1", v1, "v2", v2);
  using inner_return_t = decltype(
      (value_of(v1).array() * value_of(v2).array()).colwise().sum().matrix());
  using return_t = return_var_matrix_t<inner_return_t, Mat1, Mat2>;

  if (!is_constant<Mat1>::value && !is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_v1 = v1;
    arena_t<promote_scalar_t<var, Mat2>> arena_v2 = v2;

#ifdef NICOSTAN_AUTO_CHUNKING
    //// (NicoStan, 25 Nov: the old fixed 32-row block is removed, here and in the two branches below. A var_value
    ////  matrix of more than min(50, chunk_size) elements is a named error during an evaluation, never Stan's
    ////  whole-size body, his rules B03 / G04 (as exp.hpp). The copy of this file before the edit is in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_v1.size()))) {
      throw std::domain_error(
          "auto-chunking: columns_dot_product of a var_value matrix bigger than min(50, chunk_size) cannot run by "
          "chunks yet");
    }
#endif
    return_t res
        = (arena_v1.val().array() * arena_v2.val().array()).colwise().sum();

    reverse_pass_callback([arena_v1, arena_v2, res]() mutable {
      if (is_var_matrix<Mat1>::value) {
        arena_v1.adj().noalias() += arena_v2.val() * res.adj().asDiagonal();
      } else {
        arena_v1.adj() += arena_v2.val() * res.adj().asDiagonal();
      }
      if (is_var_matrix<Mat2>::value) {
        arena_v2.adj().noalias() += arena_v1.val() * res.adj().asDiagonal();
      } else {
        arena_v2.adj() += arena_v1.val() * res.adj().asDiagonal();
      }
    });

    return res;
  } else if (!is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<double, Mat1>> arena_v1 = value_of(v1);
    arena_t<promote_scalar_t<var, Mat2>> arena_v2 = v2;

#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_v2.size()))) {
      throw std::domain_error(
          "auto-chunking: columns_dot_product of a var_value matrix bigger than min(50, chunk_size) cannot run by "
          "chunks yet");
    }
#endif
    return_t res = (arena_v1.array() * arena_v2.val().array()).colwise().sum();

    reverse_pass_callback([arena_v1, arena_v2, res]() mutable {
      if (is_var_matrix<Mat2>::value) {
        arena_v2.adj().noalias() += arena_v1 * res.adj().asDiagonal();
      } else {
        arena_v2.adj() += arena_v1 * res.adj().asDiagonal();
      }
    });

    return res;
  } else {
    arena_t<promote_scalar_t<var, Mat1>> arena_v1 = v1;
    arena_t<promote_scalar_t<double, Mat2>> arena_v2 = value_of(v2);

#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_v1.size()))) {
      throw std::domain_error(
          "auto-chunking: columns_dot_product of a var_value matrix bigger than min(50, chunk_size) cannot run by "
          "chunks yet");
    }
#endif
    return_t res = (arena_v1.val().array() * arena_v2.array()).colwise().sum();

    reverse_pass_callback([arena_v1, arena_v2, res]() mutable {
      if (is_var_matrix<Mat2>::value) {
        arena_v1.adj().noalias() += arena_v2 * res.adj().asDiagonal();
      } else {
        arena_v1.adj() += arena_v2 * res.adj().asDiagonal();
      }
    });

    return res;
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (chunk by chunk in its own file, functions/columns_dot_product.hpp: more than min(50, chunk_size) elements during
  ////  an evaluation; the result and its adjoints in the store of the evaluation made once, the elements cut by the
  ////  calculator; the result's type Stan's own body's; Stan's own check first)
  if constexpr (::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<Mat1>::value
                && ::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<Mat2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))) {
      check_matching_sizes("columns_dot_product", "v1", v1, "v2", v2);
      using nico_result_of_stans_body = std::decay_t<decltype(nico_body_of_the_call())>;
      //// (cut CDP2: the route takes the result's type itself)
      return ::nico::chunked_functions::columns_dot_product_by_chunks<nico_result_of_stans_body>(v1, v2);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_product>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_product, false>(
          [](const auto&... nico_a) { return columns_dot_product(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return columns_dot_product(nico_a...); }(v1, v2));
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
