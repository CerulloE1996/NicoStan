#ifndef STAN_MATH_PRIM_FUN_QUAD_FORM_DIAG_HPP
#define STAN_MATH_PRIM_FUN_QUAD_FORM_DIAG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/diag_post_multiply.hpp>
#include <stan/math/prim/fun/diag_pre_multiply.hpp>
#include <type_traits>
#include <utility>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename M>
inline void quad_form_diag_prewhole(const M& m) {
  using d_t = std::decay_t<M>;
  using v_t = stan::math::var_value<double>;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using rv_t = Eigen::Matrix<v_t, 1, -1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  if constexpr (std::is_same<d_t, vec_t>::value) {
    if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(m).nico_holds_an_operation()) {
      (void)m.data();
    }
  } else if constexpr (std::is_same<d_t, rv_t>::value) {
    if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(m).nico_holds_an_operation()) {
      (void)m.data();
    }
  } else if constexpr (std::is_same<d_t, mat_t>::value) {
    const auto& st = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(m);
    if (st.nico_in_columns() || st.nico_in_rows()) {
      (void)m.data();
    }
  }
}

}  // namespace internal
#endif

template <typename EigMat, typename EigVec, require_eigen_t<EigMat>* = nullptr,
          require_eigen_vector_t<EigVec>* = nullptr>
inline auto quad_form_diag(const EigMat& mat, const EigVec& vec) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_square("quad_form_diag", "mat", mat);
  check_size_match("quad_form_diag", "rows of mat", mat.rows(), "size of vec",
                   vec.size());
  return make_holder(
      [](const auto& v, const auto& x) {
        return v.asDiagonal() * x * v.asDiagonal();
      },
      to_ref(vec), to_ref(mat));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(mat), decltype(vec)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk in its own file, functions/quad_form_diag.hpp: the K K elements of the result more than
    ////  min(50, chunk_size) during an evaluation (Rule 0's total count, not K alone); a matrix or vector the engine
    ////  holds for another operation is not read by chunks and keeps the route below)
    if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                  && ::nico::chunked_functions::quad_form_diag_has_a_chunked_route<EigMat, EigVec>::value) {
      if (::nico::chunked_functions::quad_form_diag_runs_by_chunks(mat, vec)) {
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::quad_form_diag_by_chunks(nico_result, mat, vec);
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form_diag>(mat, vec)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form_diag, false>(
          [](const auto&... nico_a) { return quad_form_diag(nico_a...); }, mat, vec);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(mat), decltype(vec)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quad_form_diag(nico_a...); }(mat, vec));
    } else {
      using v_t = return_type_t<EigMat, EigVec>;
      using dmat_eig_t = Eigen::Matrix<double, -1, -1>;
      using mat_v_t = Eigen::Matrix<v_t, -1, -1>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using d1_t = std::decay_t<EigMat>;
      using d2_t = std::decay_t<EigVec>;
      constexpr bool mat_ok = std::is_same<d1_t, mat_v_t>::value || std::is_same<d1_t, dmat_eig_t>::value;
      constexpr bool vec_ok = std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, rv_t>::value
                              || std::is_same<d2_t, dvec_t>::value || std::is_same<d2_t, drv_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && mat_ok && vec_ok) {
        if (::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::buffers_go_on_the_arena()
            && mat.rows() == mat.cols() && mat.rows() > 0 && vec.size() == mat.rows()) {
          bool mat_held = false;
          if constexpr (std::is_same<d1_t, mat_v_t>::value) {
            const auto& mst = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(mat);
            mat_held = mst.nico_in_columns() || mst.nico_in_rows();
          }
          bool vec_held = false;
          if constexpr (std::is_same<d2_t, vec_t>::value) {
            vec_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(vec).nico_holds_an_operation();
          } else if constexpr (std::is_same<d2_t, rv_t>::value) {
            vec_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(vec).nico_holds_an_operation();
          }
          const bool n_cut = (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(mat.rows()))
                              && ::nico::auto_chunking::buffer_can_wait(mat.rows())
                              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(mat.rows())));
          if (mat_held || vec_held || n_cut) {
            check_square("quad_form_diag", "mat", mat);
            check_size_match("quad_form_diag", "rows of mat", mat.rows(), "size of vec", vec.size());
            mat_v_t step1 = diag_pre_multiply(vec, mat);
            const auto& s1_st = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(step1);
            if (s1_st.nico_in_columns() || s1_st.nico_in_rows()) {
              mat_v_t out = diag_post_multiply(step1, vec);
              const auto& out_st = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(out);
              if (out_st.nico_in_columns() || out_st.nico_in_rows()) {
                return nico_plain_of_the_call(std::move(out));
              }
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("quad_form_diag", static_cast<long>(mat.size()));
      internal::quad_form_diag_prewhole(mat);
      internal::quad_form_diag_prewhole(vec);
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
