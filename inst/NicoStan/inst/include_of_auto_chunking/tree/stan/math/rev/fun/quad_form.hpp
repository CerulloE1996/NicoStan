#ifndef STAN_MATH_REV_FUN_QUAD_FORM_HPP
#define STAN_MATH_REV_FUN_QUAD_FORM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/to_var_value.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/quad_form.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/quad_form_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#endif
#include <type_traits>

namespace stan {
namespace math {

namespace internal {
template <typename Ta, int Ra, int Ca, typename Tb, int Rb, int Cb>
class quad_form_vari_alloc : public chainable_alloc {
 private:
  inline void compute(const Eigen::Matrix<double, Ra, Ca>& A,
                      const Eigen::Matrix<double, Rb, Cb>& B) {
    matrix_d Cd = B.transpose() * A * B;
    if (sym_) {
      matrix_d M = 0.5 * (Cd + Cd.transpose());
      Cd = M;
    }
    for (int j = 0; j < C_.cols(); j++) {
      for (int i = 0; i < C_.rows(); i++) {
        C_(i, j) = var(new vari(Cd(i, j), false));
      }
    }
  }

 public:
  quad_form_vari_alloc(const Eigen::Matrix<Ta, Ra, Ca>& A,
                       const Eigen::Matrix<Tb, Rb, Cb>& B,
                       bool symmetric = false)
      : A_(A), B_(B), C_(B_.cols(), B_.cols()), sym_(symmetric) {
    compute(value_of(A), value_of(B));
  }

  Eigen::Matrix<Ta, Ra, Ca> A_;
  Eigen::Matrix<Tb, Rb, Cb> B_;
  Eigen::Matrix<var, Cb, Cb> C_;
  bool sym_;
};

template <typename Ta, int Ra, int Ca, typename Tb, int Rb, int Cb>
class quad_form_vari : public vari {
 protected:
  inline void chainA(Eigen::Matrix<double, Ra, Ca>& A,
                     const Eigen::Matrix<double, Rb, Cb>& Bd,
                     const Eigen::Matrix<double, Cb, Cb>& adjC) {}
  inline void chainB(Eigen::Matrix<double, Rb, Cb>& B,
                     const Eigen::Matrix<double, Ra, Ca>& Ad,
                     const Eigen::Matrix<double, Rb, Cb>& Bd,
                     const Eigen::Matrix<double, Cb, Cb>& adjC) {}

  inline void chainA(Eigen::Matrix<var, Ra, Ca>& A,
                     const Eigen::Matrix<double, Rb, Cb>& Bd,
                     const Eigen::Matrix<double, Cb, Cb>& adjC) {
    A.adj() += Bd * adjC * Bd.transpose();
  }
  inline void chainB(Eigen::Matrix<var, Rb, Cb>& B,
                     const Eigen::Matrix<double, Ra, Ca>& Ad,
                     const Eigen::Matrix<double, Rb, Cb>& Bd,
                     const Eigen::Matrix<double, Cb, Cb>& adjC) {
    B.adj() += Ad * Bd * adjC.transpose() + Ad.transpose() * Bd * adjC;
  }

  inline void chainAB(Eigen::Matrix<Ta, Ra, Ca>& A,
                      Eigen::Matrix<Tb, Rb, Cb>& B,
                      const Eigen::Matrix<double, Ra, Ca>& Ad,
                      const Eigen::Matrix<double, Rb, Cb>& Bd,
                      const Eigen::Matrix<double, Cb, Cb>& adjC) {
    chainA(A, Bd, adjC);
    chainB(B, Ad, Bd, adjC);
  }

 public:
  quad_form_vari(const Eigen::Matrix<Ta, Ra, Ca>& A,
                 const Eigen::Matrix<Tb, Rb, Cb>& B, bool symmetric = false)
      : vari(0.0) {
    impl_ = new quad_form_vari_alloc<Ta, Ra, Ca, Tb, Rb, Cb>(A, B, symmetric);
  }

  virtual void chain() {
    matrix_d adjC = impl_->C_.adj();

    chainAB(impl_->A_, impl_->B_, value_of(impl_->A_), value_of(impl_->B_),
            adjC);
  }

  quad_form_vari_alloc<Ta, Ra, Ca, Tb, Rb, Cb>* impl_;
};

/**
 * Return the quadratic form \f$ B^T A B \f$.
 *
 * Symmetry of the resulting matrix is not guaranteed due to numerical
 * precision.
 *
 * @tparam Mat1 type of the first (square) matrix
 * @tparam Mat2 type of the second matrix
 *
 * @param A square matrix
 * @param B second matrix
 * @param symmetric indicates whether the output should be made symmetric
 * @return The quadratic form
 * @throws std::invalid_argument if A is not square, or if A cannot be
 * multiplied by B
 */
template <typename Mat1, typename Mat2,
          require_all_matrix_t<Mat1, Mat2>* = nullptr,
          require_any_var_matrix_t<Mat1, Mat2>* = nullptr>
inline auto quad_form_impl(const Mat1& A, const Mat2& B, bool symmetric) {
  check_square("quad_form", "A", A);
  check_multiplicable("quad_form", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: the old routes of a fixed width of 32 are gone; what
  ////  reaches Stan's own body bigger than min(48, chunk_size - 1) stops with the error naming it, until the chunked route
  ////  of its owner, Autochunking #3, takes it)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: quad_form bigger than min(48, chunk_size - 1) cannot run by chunks yet",
      static_cast<long>(A.size() + B.size()));
#endif

  using return_t
      = return_var_matrix_t<decltype(value_of(B).transpose().eval()
                                     * value_of(A) * value_of(B).eval()),
                            Mat1, Mat2>;

  if (!is_constant<Mat1>::value && !is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_A = A;
    arena_t<promote_scalar_t<var, Mat2>> arena_B = B;

    check_not_nan("multiply", "A", value_of(arena_A));
    check_not_nan("multiply", "B", value_of(arena_B));

    //// (the old route of a fixed width of 32 for at most 7 columns of B removed 25 Nov: Stan's own body below; the
    ////  file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    auto arena_res = to_arena(value_of(arena_B).transpose() * value_of(arena_A)
                              * value_of(arena_B));

    if (symmetric) {
      arena_res += arena_res.transpose().eval();
    }

    return_t res = arena_res;

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      auto C_adj_B_t = (res.adj() * value_of(arena_B).transpose()).eval();

      if (is_var_matrix<Mat1>::value) {
        arena_A.adj().noalias() += value_of(arena_B) * C_adj_B_t;
      } else {
        arena_A.adj() += value_of(arena_B) * C_adj_B_t;
      }

      if (is_var_matrix<Mat2>::value) {
        arena_B.adj().noalias()
            += value_of(arena_A) * C_adj_B_t.transpose()
               + value_of(arena_A).transpose() * value_of(arena_B) * res.adj();
      } else {
        arena_B.adj()
            += value_of(arena_A) * C_adj_B_t.transpose()
               + value_of(arena_A).transpose() * value_of(arena_B) * res.adj();
      }
    });

    return res;
  } else if (!is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<double, Mat1>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, Mat2>> arena_B = B;

    check_not_nan("multiply", "A", arena_A);
    check_not_nan("multiply", "B", arena_B.val());

    //// (the old route of a fixed width of 32 for at most 7 columns of B removed 25 Nov: Stan's own body below; the
    ////  file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    auto arena_res
        = to_arena(value_of(arena_B).transpose() * arena_A * value_of(arena_B));

    if (symmetric) {
      arena_res += arena_res.transpose().eval();
    }

    return_t res = arena_res;

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      auto C_adj_B_t = (res.adj() * value_of(arena_B).transpose());

      if (is_var_matrix<Mat2>::value) {
        arena_B.adj().noalias()
            += arena_A * C_adj_B_t.transpose()
               + arena_A.transpose() * value_of(arena_B) * res.adj();
      } else {
        arena_B.adj() += arena_A * C_adj_B_t.transpose()
                         + arena_A.transpose() * value_of(arena_B) * res.adj();
      }
    });

    return res;
  } else {
    arena_t<promote_scalar_t<var, Mat1>> arena_A = A;
    arena_t<promote_scalar_t<double, Mat2>> arena_B = value_of(B);

    check_not_nan("multiply", "A", value_of(arena_A));
    check_not_nan("multiply", "B", arena_B);

    //// (the old route of a fixed width of 32 for at most 7 columns of B removed 25 Nov: Stan's own body below; the
    ////  file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    auto arena_res
        = to_arena(arena_B.transpose() * value_of(arena_A) * arena_B);

    if (symmetric) {
      arena_res += arena_res.transpose().eval();
    }

    return_t res = arena_res;

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      auto C_adj_B_t = (res.adj() * arena_B.transpose());

      if (is_var_matrix<Mat1>::value) {
        arena_A.adj().noalias() += arena_B * C_adj_B_t;
      } else {
        arena_A.adj() += arena_B * C_adj_B_t;
      }
    });

    return res;
  }
}
}  // namespace internal

/**
 * Return the quadratic form \f$ B^T A B \f$.
 *
 * Symmetry of the resulting matrix is not guaranteed due to numerical
 * precision.
 *
 * @tparam EigMat1 type of the first (square) matrix
 * @tparam EigMat2 type of the second matrix
 *
 * @param A square matrix
 * @param B second matrix
 * @param symmetric indicates whether the output should be made symmetric
 * @return The quadratic form, which is a symmetric matrix.
 * @throws std::invalid_argument if A is not square, or if A cannot be
 * multiplied by B
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_not_eigen_col_vector_t<EigMat2>* = nullptr,
          require_any_vt_var<EigMat1, EigMat2>* = nullptr>
inline promote_scalar_t<var, EigMat2> quad_form(const EigMat1& A,
                                                const EigMat2& B,
                                                bool symmetric = false) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> promote_scalar_t<stan::math::var, EigMat2> {
#endif

  check_square("quad_form", "A", A);
  check_multiplicable("quad_form", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: the old routes of a fixed width of 32 are gone; what
  ////  reaches Stan's own body bigger than min(48, chunk_size - 1) stops with the error naming it, until the chunked route
  ////  of its owner, Autochunking #3, takes it)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: quad_form bigger than min(48, chunk_size - 1) cannot run by chunks yet",
      static_cast<long>(A.size() + B.size()));
#endif
  //// (the old route of a fixed width of 32 for at most 7 columns of B removed 25 Nov: Stan's own body below; the
  ////  file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)

  auto* baseVari = new internal::quad_form_vari<
      value_type_t<EigMat1>, EigMat1::RowsAtCompileTime,
      EigMat1::ColsAtCompileTime, value_type_t<EigMat2>,
      EigMat2::RowsAtCompileTime, EigMat2::ColsAtCompileTime>(A, B, symmetric);

  return baseVari->impl_->C_;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B), decltype(symmetric)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form>(A, B, symmetric)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form, false>(
          [](const auto&... nico_a) { return quad_form(nico_a...); }, A, B, symmetric);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B), decltype(symmetric)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quad_form(nico_a...); }(A, B, symmetric));
    } else {
      //// (cut QFM1: B of more than min(48, chunk_size - 1) columns, chunk by chunk in its own file, functions/quad_form.hpp;
      ////  fewer columns keep the route below)
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (::nico::chunked_functions::quad_form_of_a_matrix_runs_by_chunks(A, B)) {
          nico_plain_of_the_call nico_result;
          ::nico::chunked_functions::quad_form_of_a_matrix_by_chunks(nico_result, A, B, symmetric);
          return nico_result;
        }
      }
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        const Eigen::Index N = B.rows();
        const Eigen::Index K = B.cols();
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
        if (A.rows() == A.cols()
            && A.cols() == N
            && N > 0
            && K > 0
            && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K))
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) || nico_is_held(A) || nico_is_held(B))
            && ::nico::auto_chunking::buffer_can_wait(N)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
          //// (cut QF1b: route 2's form, the chunked multiply and transpose routes, for every call this gate takes. The
          ////  old body made q, a K x K matrix of nodes, and two fixed arrays of 50 nodes during sampling, gated on K
          ////  alone (one axis), and N K col() gathers)
          auto Q = stan::math::multiply(stan::math::transpose(B), stan::math::multiply(A, B));
          if (symmetric) {
            return stan::math::multiply(0.5, stan::math::add(Q, stan::math::transpose(Q)));
          }
          return Q;
        } else if (A.rows() == A.cols() && A.cols() == N && N > 0 && K > 7
                   && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) || ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)) || nico_is_held(A) || nico_is_held(B))
                   && ::nico::auto_chunking::more_than_one_chunk()) {
          auto Q = stan::math::multiply(stan::math::transpose(B), stan::math::multiply(A, B));
          if (symmetric) {
            return stan::math::multiply(0.5, stan::math::add(Q, stan::math::transpose(Q)));
          }
          return Q;
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("quad_form", std::max(ncf::elements_of_an_operand(A), ncf::elements_of_an_operand(B)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the quadratic form \f$ B^T A B \f$.
 *
 * @tparam EigMat type of the matrix
 * @tparam ColVec type of the vector
 *
 * @param A square matrix
 * @param B vector
 * @param symmetric indicates whether the output should be made symmetric
 * @return The quadratic form (a scalar).
 * @throws std::invalid_argument if A is not square, or if A cannot be
 * multiplied by B
 */
template <typename EigMat, typename ColVec, require_eigen_t<EigMat>* = nullptr,
          require_eigen_col_vector_t<ColVec>* = nullptr,
          require_any_vt_var<EigMat, ColVec>* = nullptr>
inline var quad_form(const EigMat& A, const ColVec& B, bool symmetric = false) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  check_square("quad_form", "A", A);
  check_multiplicable("quad_form", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: the old routes of a fixed width of 32 are gone; what
  ////  reaches Stan's own body bigger than min(48, chunk_size - 1) stops with the error naming it, until the chunked route
  ////  of its owner, Autochunking #3, takes it)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: quad_form bigger than min(48, chunk_size - 1) cannot run by chunks yet",
      static_cast<long>(A.size() + B.size()));
#endif
  //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
  ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)

  auto* baseVari = new internal::quad_form_vari<
      value_type_t<EigMat>, EigMat::RowsAtCompileTime,
      EigMat::ColsAtCompileTime, value_type_t<ColVec>,
      ColVec::RowsAtCompileTime, 1>(A, B, symmetric);

  return baseVari->impl_->C_(0, 0);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B), decltype(symmetric)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk in its own file, functions/quad_form.hpp: the K K elements of A more than min(48, chunk_size - 1)
    ////  during an evaluation, Rule 0's total count, not K alone)
    if constexpr (std::is_same<nico_plain_of_the_call, stan::math::var>::value) {
      if (::nico::chunked_functions::quad_form_of_a_column_runs_by_chunks(A, B)) {
        return ::nico::chunked_functions::quad_form_of_a_column_by_chunks(A, B);
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form>(A, B, symmetric)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form, false>(
          [](const auto&... nico_a) { return quad_form(nico_a...); }, A, B, symmetric);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B), decltype(symmetric)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quad_form(nico_a...); }(A, B, symmetric));
    } else {
      if constexpr ((std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                     || std::is_same<std::decay_t<EigMat>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<ColVec>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<ColVec>, Eigen::Matrix<double, -1, 1>>::value)) {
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
        if (A.rows() == A.cols() && A.cols() == B.rows() && B.size() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.rows())) || nico_is_held(A) || nico_is_held(B))
            && ::nico::auto_chunking::buffer_can_wait(B.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.rows()))) {
          return stan::math::dot_product(B, stan::math::multiply(A, B));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("quad_form", std::max(ncf::elements_of_an_operand(A), ncf::elements_of_an_operand(B)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the quadratic form \f$ B^T A B \f$.
 *
 * Symmetry of the resulting matrix is not guaranteed due to numerical
 * precision.
 *
 * This overload handles arguments where one of Mat1 or Mat2 are
 * `var_value<T>` where `T` is an Eigen type. The other type can
 * also be a `var_value` or it can be a matrix type that inherits
 * from EigenBase
 *
 * @tparam Mat1 type of the first (square) matrix
 * @tparam Mat2 type of the second matrix
 *
 * @param A square matrix
 * @param B second matrix
 * @param symmetric indicates whether the output should be made symmetric
 * @return The quadratic form, which is a symmetric matrix.
 * @throws std::invalid_argument if A is not square, or if A cannot be
 * multiplied by B
 */
template <typename Mat1, typename Mat2,
          require_all_matrix_t<Mat1, Mat2>* = nullptr,
          require_not_col_vector_t<Mat2>* = nullptr,
          require_any_var_matrix_t<Mat1, Mat2>* = nullptr>
inline auto quad_form(const Mat1& A, const Mat2& B, bool symmetric = false) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return internal::quad_form_impl(A, B, symmetric);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (cut QFV2: a var_value matrix (or one with a plain operand) takes the Eigen matrix overload's route,
  ////  functions/quad_form.hpp, into the lambda's own result type; stock's checks and symmetric step inside it)
  if (::nico::chunked_functions::quad_form_of_a_matrix_runs_by_chunks(A, B)) {
    std::decay_t<decltype(nico_body_of_the_call())> nico_result;
    ::nico::chunked_functions::quad_form_of_a_matrix_by_chunks(nico_result, A, B, symmetric);
    return nico_result;
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B), decltype(symmetric)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form>(A, B, symmetric)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form, false>(
          [](const auto&... nico_a) { return quad_form(nico_a...); }, A, B, symmetric);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B), decltype(symmetric)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quad_form(nico_a...); }(A, B, symmetric));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("quad_form", std::max(ncf::elements_of_an_operand(A), ncf::elements_of_an_operand(B)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the quadratic form \f$ B^T A B \f$.
 *
 * This overload handles arguments where one of Mat or Vec are
 * `var_value<T>` where `T` is an Eigen type. The other type can
 * also be a `var_value`, or it can be a type that inherits from
 * EigenBase
 *
 * @tparam Mat type of the matrix
 * @tparam Vec type of the vector
 *
 * @param A square matrix
 * @param B vector
 * @param symmetric indicates whether the output should be made symmetric
 * @return The quadratic form (a scalar).
 * @throws std::invalid_argument if A is not square, or if A cannot be
 * multiplied by B
 */
template <typename Mat, typename Vec, require_matrix_t<Mat>* = nullptr,
          require_col_vector_t<Vec>* = nullptr,
          require_any_var_matrix_t<Mat, Vec>* = nullptr>
inline var quad_form(const Mat& A, const Vec& B, bool symmetric = false) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut QFV1: at the overload's top, before Stan's body and its named stop, as rev/fun/cbrt.hpp: a var_value of a
  ////  matrix or of a column (or one of each with a plain operand) takes the Eigen column overload's route,
  ////  functions/quad_form.hpp, stock's check_square and check_multiplicable first inside it; for a column the
  ////  symmetric form is the same number)
  if (::nico::chunked_functions::quad_form_of_a_column_runs_by_chunks(A, B)) {
    return ::nico::chunked_functions::quad_form_of_a_column_by_chunks(A, B);
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return internal::quad_form_impl(A, B, symmetric)(0, 0);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B), decltype(symmetric)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form>(A, B, symmetric)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form, false>(
          [](const auto&... nico_a) { return quad_form(nico_a...); }, A, B, symmetric);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B), decltype(symmetric)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quad_form(nico_a...); }(A, B, symmetric));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("quad_form", std::max(ncf::elements_of_an_operand(A), ncf::elements_of_an_operand(B)));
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
