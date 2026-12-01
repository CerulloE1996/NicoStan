#ifndef STAN_MATH_REV_FUN_COLUMNS_DOT_SELF_HPP
#define STAN_MATH_REV_FUN_COLUMNS_DOT_SELF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/columns_dot_self_declared.hpp>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/columns_dot_self.hpp>

namespace stan {
namespace math {

/**
 * Returns the dot product of each column of a matrix with itself.
 *
 * @tparam Mat An Eigen matrix with a `var` scalar type.
 * @param x Matrix.
 */
template <typename Mat, require_eigen_vt<is_var, Mat>* = nullptr>
inline Eigen::Matrix<var, 1, Mat::ColsAtCompileTime> columns_dot_self(
    const Mat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<stan::math::var, 1, Mat::ColsAtCompileTime> {
#endif

  Eigen::Matrix<var, 1, Mat::ColsAtCompileTime> ret(1, x.cols());
  for (size_type i = 0; i < x.cols(); i++) {
    ret(i) = dot_self(x.col(i));
  }
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (agent 029, 25 Nov: a plain matrix of vars of more than min(50, chunk_size) elements whose result row, C, is no
  ////  bigger than min(50, chunk_size): chunk by chunk, functions/columns_dot_self.hpp; the old routes below are kept)
  if constexpr (::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<Mat>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols()))) {
      return ::nico::chunked_functions::columns_dot_self_of_a_plain_matrix_by_chunks<
          Eigen::Matrix<stan::math::var, 1, Mat::ColsAtCompileTime>>(x);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_self>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_self, false>(
          [](const auto&... nico_a) { return columns_dot_self(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return columns_dot_self(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    && std::is_same<std::decay_t<Mat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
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
        if (R > 0 && C > 0) {
          if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_is_held(x)) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            if (reinterpret_cast<const mat_st_t&>(x).nico_in_columns()) {
              Eigen::Matrix<stan::math::var_value<double>, 1, -1> ret(1, C);
              for (Eigen::Index j = 0; j < C; j++) {
                ret.coeffRef(j) = stan::math::dot_self(stan::math::col(x, static_cast<int>(j + 1)));
              }
              return ret;
            }
          }
          if (::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            if (reinterpret_cast<const mat_st_t&>(x).nico_in_rows()) {
              auto r0 = stan::math::to_vector(stan::math::row(x, 1));
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> acc = stan::math::elt_multiply(r0, r0);
              for (Eigen::Index i = 1; i < R; i++) {
                auto ri = stan::math::to_vector(stan::math::row(x, static_cast<int>(i + 1)));
                acc = stan::math::add(acc, stan::math::elt_multiply(ri, ri));
              }
              return stan::math::transpose(acc);
            }
          }
        }
      } else if constexpr (std::is_same<std::decay_t<Mat>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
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
        if (x.rows() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows())) || nico_is_held(x))
            && ::nico::auto_chunking::buffer_can_wait(x.rows())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.rows()))) {
          nico_plain_of_the_call res(1, 1);
          res.coeffRef(0) = stan::math::dot_self(x);
          return res;
        }
      } else if constexpr (std::is_same<std::decay_t<Mat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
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
        if (x.cols() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols())) || nico_is_held(x))
            && ::nico::auto_chunking::buffer_can_wait(x.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.cols()))) {
          auto vx = stan::math::to_vector(x);
          return stan::math::transpose(stan::math::elt_multiply(vx, vx));
        }
      }
      //// (cut CDS2: a plain matrix of vars no branch above took (a parameter, a local matrix of vars) with more than
      ////  min(48, chunk_size - 1) columns: the var_value route, functions/columns_dot_self.hpp, its nodes into the store
      ////  chunk by chunk, the result a row held over the two stores)
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    && std::is_same<std::decay_t<Mat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
          return ::nico::chunked_functions::columns_dot_self_by_chunks<nico_plain_of_the_call>(x);
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("columns_dot_self", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the dot product of each column of a matrix with itself.
 *
 * @tparam Mat A `var_value<>` with an inner matrix type.
 * @param x Matrix.
 */
template <typename Mat, require_var_matrix_t<Mat>* = nullptr>
inline auto columns_dot_self(const Mat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  using ret_type
      = return_var_matrix_t<decltype(x.val().colwise().squaredNorm()), Mat>;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (NicoStan, 25 Nov: the old fixed 32-row block is removed. A var_value matrix of more than min(50, chunk_size)
  ////  elements is a named error during an evaluation, never Stan's whole-size body, his rules B03 / G04 (as exp.hpp).
  ////  The copy of this file before the edit is in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
    throw std::domain_error(
        "auto-chunking: columns_dot_self of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks "
        "yet");
  }
#endif
  arena_t<ret_type> res = x.val().colwise().squaredNorm();
  if (x.size() >= 0) {
    reverse_pass_callback([res, x]() mutable {
      x.adj() += x.val() * (2 * res.adj()).asDiagonal();
    });
  }
  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (chunk by chunk in its own file, functions/columns_dot_self.hpp: a var_value of more than min(50, chunk_size)
  ////  elements during an evaluation; the result and its adjoints in the store of the evaluation made once, the
  ////  elements cut by the calculator; the result's type Stan's own body's)
  if constexpr (::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<Mat>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
      using nico_result_of_stans_body = std::decay_t<decltype(nico_body_of_the_call())>;
      //// (cut CDS2: the route takes the result's type itself)
      return ::nico::chunked_functions::columns_dot_self_by_chunks<nico_result_of_stans_body>(x);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_self>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_self, false>(
          [](const auto&... nico_a) { return columns_dot_self(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return columns_dot_self(nico_a...); }(x));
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
