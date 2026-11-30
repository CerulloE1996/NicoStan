#ifndef STAN_MATH_REV_FUN_TRACE_QUAD_FORM_HPP
#define STAN_MATH_REV_FUN_TRACE_QUAD_FORM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_quad_form_declared.hpp>
#include <array>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/fun/to_var_value.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/trace_quad_form.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <stan/math/rev/fun/sum.hpp>
#endif
#include <type_traits>

namespace stan {
namespace math {
namespace internal {
template <typename Ta, int Ra, int Ca, typename Tb, int Rb, int Cb>
class trace_quad_form_vari_alloc : public chainable_alloc {
 public:
  trace_quad_form_vari_alloc(const Eigen::Matrix<Ta, Ra, Ca>& A,
                             const Eigen::Matrix<Tb, Rb, Cb>& B)
      : A_(A), B_(B) {}

  double compute() { return trace_quad_form(value_of(A_), value_of(B_)); }

  Eigen::Matrix<Ta, Ra, Ca> A_;
  Eigen::Matrix<Tb, Rb, Cb> B_;
};

template <typename Ta, int Ra, int Ca, typename Tb, int Rb, int Cb>
class trace_quad_form_vari : public vari {
 protected:
  static inline void chainA(Eigen::Matrix<double, Ra, Ca>& A,
                            const Eigen::Matrix<double, Rb, Cb>& Bd,
                            double adjC) {}
  static inline void chainB(Eigen::Matrix<double, Rb, Cb>& B,
                            const Eigen::Matrix<double, Ra, Ca>& Ad,
                            const Eigen::Matrix<double, Rb, Cb>& Bd,
                            double adjC) {}

  static inline void chainA(Eigen::Matrix<var, Ra, Ca>& A,
                            const Eigen::Matrix<double, Rb, Cb>& Bd,
                            double adjC) {
    A.adj() += adjC * Bd * Bd.transpose();
  }
  static inline void chainB(Eigen::Matrix<var, Rb, Cb>& B,
                            const Eigen::Matrix<double, Ra, Ca>& Ad,
                            const Eigen::Matrix<double, Rb, Cb>& Bd,
                            double adjC) {
    B.adj() += adjC * (Ad + Ad.transpose()) * Bd;
  }

  inline void chainAB(Eigen::Matrix<Ta, Ra, Ca>& A,
                      Eigen::Matrix<Tb, Rb, Cb>& B,
                      const Eigen::Matrix<double, Ra, Ca>& Ad,
                      const Eigen::Matrix<double, Rb, Cb>& Bd, double adjC) {
    chainA(A, Bd, adjC);
    chainB(B, Ad, Bd, adjC);
  }

 public:
  explicit trace_quad_form_vari(
      trace_quad_form_vari_alloc<Ta, Ra, Ca, Tb, Rb, Cb>* impl)
      : vari(impl->compute()), impl_(impl) {}

  virtual void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    chainAB(impl_->A_, impl_->B_, value_of(impl_->A_), value_of(impl_->B_),
            adj_);
  }

  trace_quad_form_vari_alloc<Ta, Ra, Ca, Tb, Rb, Cb>* impl_;
};
}  // namespace internal

template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_any_st_var<EigMat1, EigMat2>* = nullptr>
inline return_type_t<EigMat1, EigMat2> trace_quad_form(const EigMat1& A,
                                                       const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of B's columns, stock's own partials,
  ////  functions/trace_quad_form.hpp)
  if (::nico::chunked_functions::trace_quad_form_runs_by_chunks(A, B)) {
    return ::nico::chunked_functions::trace_quad_form_by_chunks<return_type_t<EigMat1, EigMat2>>(A, B);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<EigMat1, EigMat2> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_quad_form",
                                                                static_cast<long>(A.size() + B.size()));
#endif

  using Ta = value_type_t<EigMat1>;
  using Tb = value_type_t<EigMat2>;
  constexpr int Ra = EigMat1::RowsAtCompileTime;
  constexpr int Ca = EigMat1::ColsAtCompileTime;
  constexpr int Rb = EigMat2::RowsAtCompileTime;
  constexpr int Cb = EigMat2::ColsAtCompileTime;
  check_square("trace_quad_form", "A", A);
  check_multiplicable("trace_quad_form", "A", A, "B", B);

  auto* baseVari
      = new internal::trace_quad_form_vari_alloc<Ta, Ra, Ca, Tb, Rb, Cb>(A, B);

  return var(
      new internal::trace_quad_form_vari<Ta, Ra, Ca, Tb, Rb, Cb>(baseVari));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_quad_form>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_quad_form, false>(
          [](const auto&... nico_a) { return trace_quad_form(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_quad_form(nico_a...); }(A, B));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, stan::math::var_value<double>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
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
        const bool any_held = nico_is_held(A) || nico_is_held(B);
        if (A.rows() == A.cols() && A.cols() == B.rows() && B.rows() > 0 && B.cols() > 0
            && (((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.rows())) || any_held) && ::nico::auto_chunking::buffer_can_wait(B.rows()) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.rows())))
                || ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.cols())) || any_held) && ::nico::auto_chunking::buffer_can_wait(B.cols()) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.cols()))))) {
          return stan::math::sum(stan::math::elt_multiply(B, stan::math::multiply(A, B)));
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
 * Compute trace(B^T A B).
 *
 * This overload handles arguments where one of Mat1 or Mat2 are
 * `var_value<T>` where `T` is an Eigen type. The other type can
 * also be a `var_value` or it can be a type that inherits
 * from EigenBase
 *
 * @tparam Mat1 type of the first matrix
 * @tparam Mat2 type of the second matrix
 *
 * @param A matrix
 * @param B matrix
 * @return The trace of B^T A B
 * @throw std::domain_error if A is not square
 * @throw std::domain_error if A cannot be multiplied by B
 */
template <typename Mat1, typename Mat2,
          require_all_matrix_t<Mat1, Mat2>* = nullptr,
          require_any_var_matrix_t<Mat1, Mat2>* = nullptr>
inline var trace_quad_form(const Mat1& A, const Mat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of B's columns, stock's own partials,
  ////  functions/trace_quad_form.hpp)
  if (::nico::chunked_functions::trace_quad_form_runs_by_chunks(A, B)) {
    return ::nico::chunked_functions::trace_quad_form_by_chunks<stan::math::var>(A, B);
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_quad_form",
                                                                static_cast<long>(A.size() + B.size()));
#endif

  check_square("trace_quad_form", "A", A);
  check_multiplicable("trace_quad_form", "A", A, "B", B);

  var res;

  //// (the three old routes of a fixed width of 32 removed 25 Nov: Stan's own body in each branch below; the file
  ////  before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: what reaches Stan's own body bigger than min(50,
  ////  chunk_size) stops with the error naming it, until the chunked route of its owner, Autochunking #3, takes it)
  //// (agent 102, 25 Nov: the stop of before, kept as a comment; stop_if_stans_whole_body_would_run above runs first)
  // #ifdef NICOSTAN_AUTO_CHUNKING
  //   ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //       "auto-chunking: trace_quad_form of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
  //       static_cast<long>(A.size() + B.size()));
  // #endif
  if (!is_constant<Mat1>::value && !is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_A = A;
    arena_t<promote_scalar_t<var, Mat2>> arena_B = B;

    res = (value_of(arena_B).transpose() * value_of(arena_A)
           * value_of(arena_B))
              .trace();

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      if (is_var_matrix<Mat1>::value) {
        arena_A.adj().noalias()
            += res.adj() * value_of(arena_B) * value_of(arena_B).transpose();
      } else {
        arena_A.adj()
            += res.adj() * value_of(arena_B) * value_of(arena_B).transpose();
      }

      if (is_var_matrix<Mat2>::value) {
        arena_B.adj().noalias()
            += res.adj() * (value_of(arena_A) + value_of(arena_A).transpose())
               * value_of(arena_B);
      } else {
        arena_B.adj() += res.adj()
                         * (value_of(arena_A) + value_of(arena_A).transpose())
                         * value_of(arena_B);
      }
    });
  } else if (!is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<double, Mat1>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, Mat2>> arena_B = B;

    res = (value_of(arena_B).transpose() * value_of(arena_A)
           * value_of(arena_B))
              .trace();

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      if (is_var_matrix<Mat2>::value) {
        arena_B.adj().noalias()
            += res.adj() * (arena_A + arena_A.transpose()) * value_of(arena_B);
      } else {
        arena_B.adj()
            += res.adj() * (arena_A + arena_A.transpose()) * value_of(arena_B);
      }
    });
  } else {
    arena_t<promote_scalar_t<var, Mat1>> arena_A = A;
    arena_t<promote_scalar_t<double, Mat2>> arena_B = value_of(B);

    res = (arena_B.transpose() * value_of(arena_A) * arena_B).trace();

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      if (is_var_matrix<Mat1>::value) {
        arena_A.adj().noalias() += res.adj() * arena_B * arena_B.transpose();
      } else {
        arena_A.adj() += res.adj() * arena_B * arena_B.transpose();
      }
    });
  }

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_quad_form>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_quad_form, false>(
          [](const auto&... nico_a) { return trace_quad_form(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_quad_form(nico_a...); }(A, B));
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
