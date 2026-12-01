#ifndef STAN_MATH_REV_FUN_MDIVIDE_LEFT_SPD_HPP
#define STAN_MATH_REV_FUN_MDIVIDE_LEFT_SPD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once_declared.hpp>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/mdivide_left_spd.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#endif
#include <vector>

//// (the old fixed 32-column blocks of every overload, with their whole arena results made in the call, are gone
////  (25 Nov), copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov;
////  an operand bigger than min(50, chunk_size) stops naming the call until a design trace passes review,
////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md, rules B03 / G04)

namespace stan {
namespace math {
namespace internal {

template <int R1, int C1, int R2, int C2>
class mdivide_left_spd_alloc : public chainable_alloc {
 public:
  virtual ~mdivide_left_spd_alloc() {}

  Eigen::LLT<Eigen::Matrix<double, R1, C1>> llt_;
  Eigen::Matrix<double, R2, C2> C_;
};

template <int R1, int C1, int R2, int C2>
class mdivide_left_spd_vv_vari : public vari {
 public:
  int M_;  // A.rows() = A.cols() = B.rows()
  int N_;  // B.cols()
  vari **variRefA_;
  vari **variRefB_;
  vari **variRefC_;
  mdivide_left_spd_alloc<R1, C1, R2, C2> *alloc_;

  mdivide_left_spd_vv_vari(const Eigen::Matrix<var, R1, C1> &A,
                           const Eigen::Matrix<var, R2, C2> &B)
      : vari(0.0),
        M_(A.rows()),
        N_(B.cols()),
        variRefA_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * A.rows()
                                                       * A.cols()))),
        variRefB_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        variRefC_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        alloc_(new mdivide_left_spd_alloc<R1, C1, R2, C2>()) {
    Eigen::Map<matrix_vi>(variRefA_, M_, M_) = A.vi();
    Eigen::Map<matrix_vi>(variRefB_, M_, N_) = B.vi();
    alloc_->C_ = B.val();
    alloc_->llt_ = A.val().llt();
    check_pos_definite("mdivide_left_spd", "A", alloc_->llt_);
    alloc_->llt_.solveInPlace(alloc_->C_);

    Eigen::Map<matrix_vi>(variRefC_, M_, N_)
        = alloc_->C_.unaryExpr([](double x) { return new vari(x, false); });
  }

  virtual void chain() {
    matrix_d adjB = Eigen::Map<matrix_vi>(variRefC_, M_, N_).adj();
    alloc_->llt_.solveInPlace(adjB);
    Eigen::Map<matrix_vi>(variRefA_, M_, M_).adj()
        -= adjB * alloc_->C_.transpose();
    Eigen::Map<matrix_vi>(variRefB_, M_, N_).adj() += adjB;
  }
};

template <int R1, int C1, int R2, int C2>
class mdivide_left_spd_dv_vari : public vari {
 public:
  int M_;  // A.rows() = A.cols() = B.rows()
  int N_;  // B.cols()
  vari **variRefB_;
  vari **variRefC_;
  mdivide_left_spd_alloc<R1, C1, R2, C2> *alloc_;

  mdivide_left_spd_dv_vari(const Eigen::Matrix<double, R1, C1> &A,
                           const Eigen::Matrix<var, R2, C2> &B)
      : vari(0.0),
        M_(A.rows()),
        N_(B.cols()),
        variRefB_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        variRefC_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        alloc_(new mdivide_left_spd_alloc<R1, C1, R2, C2>()) {
    alloc_->C_ = B.val();
    Eigen::Map<matrix_vi>(variRefB_, M_, N_) = B.vi();
    alloc_->llt_ = A.llt();
    check_pos_definite("mdivide_left_spd", "A", alloc_->llt_);
    alloc_->llt_.solveInPlace(alloc_->C_);

    Eigen::Map<matrix_vi>(variRefC_, M_, N_)
        = alloc_->C_.unaryExpr([](double x) { return new vari(x, false); });
  }

  virtual void chain() {
    matrix_d adjB = Eigen::Map<matrix_vi>(variRefC_, M_, N_).adj();
    alloc_->llt_.solveInPlace(adjB);
    Eigen::Map<matrix_vi>(variRefB_, M_, N_).adj() += adjB;
  }
};

template <int R1, int C1, int R2, int C2>
class mdivide_left_spd_vd_vari : public vari {
 public:
  int M_;  // A.rows() = A.cols() = B.rows()
  int N_;  // B.cols()
  vari **variRefA_;
  vari **variRefC_;
  mdivide_left_spd_alloc<R1, C1, R2, C2> *alloc_;

  mdivide_left_spd_vd_vari(const Eigen::Matrix<var, R1, C1> &A,
                           const Eigen::Matrix<double, R2, C2> &B)
      : vari(0.0),
        M_(A.rows()),
        N_(B.cols()),
        variRefA_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * A.rows()
                                                       * A.cols()))),
        variRefC_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        alloc_(new mdivide_left_spd_alloc<R1, C1, R2, C2>()) {
    Eigen::Map<matrix_vi>(variRefA_, M_, M_) = A.vi();
    alloc_->llt_ = A.val().llt();
    check_pos_definite("mdivide_left_spd", "A", alloc_->llt_);
    alloc_->C_ = alloc_->llt_.solve(B);

    Eigen::Map<matrix_vi>(variRefC_, M_, N_)
        = alloc_->C_.unaryExpr([](double x) { return new vari(x, false); });
  }

  virtual void chain() {
    matrix_d adjC = Eigen::Map<matrix_vi>(variRefC_, M_, N_).adj();
    Eigen::Map<matrix_vi>(variRefA_, M_, M_).adj()
        -= alloc_->llt_.solve(adjC * alloc_->C_.transpose());
  }
};
}  // namespace internal

template <
    typename EigMat1, typename EigMat2,
    require_all_eigen_matrix_base_vt<is_var, EigMat1, EigMat2> * = nullptr>
inline Eigen::Matrix<var, EigMat1::RowsAtCompileTime,
                     EigMat2::ColsAtCompileTime>
mdivide_left_spd(const EigMat1 &A, const EigMat2 &b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: a plain matrix of vars A and a plain column of vars b: stock's checks in stock's order, then
  ////  Eigen's own LLT of A in place in a block of the storage made once and the column solved through it by blocks of
  ////  the calculator's chunk length, Stan's own reverse through the same held factor,
  ////  functions/solve_of_a_column_through_a_factor_held_once.hpp)
  if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<var, -1, -1>>::value
                && std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<var, -1, 1>>::value) {
    if (A.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(b)) {
      check_multiplicable("mdivide_left_spd", "A", A, "b", b);
      check_symmetric("mdivide_left_spd", "A", A);
      check_not_nan("mdivide_left_spd", "A", A);
      return ::nico::chunked_functions::mdivide_left_spd_by_chunks<Eigen::Matrix<var, -1, 1>>(A, b);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<stan::math::var, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_spd", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
#endif

  constexpr int R1 = EigMat1::RowsAtCompileTime;
  constexpr int C1 = EigMat1::ColsAtCompileTime;
  constexpr int R2 = EigMat2::RowsAtCompileTime;
  constexpr int C2 = EigMat2::ColsAtCompileTime;
  static constexpr const char *function = "mdivide_left_spd";
  check_multiplicable(function, "A", A, "b", b);
  const auto &A_ref = to_ref(A);
  check_symmetric(function, "A", A_ref);
  check_not_nan(function, "A", A_ref);
  if (A.size() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_spd bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  // NOTE: this is not a memory leak, this vari is used in the
  // expression graph to evaluate the adjoint, but is not needed
  // for the returned matrix.  Memory will be cleaned up with the
  // arena allocator.
  internal::mdivide_left_spd_vv_vari<R1, C1, R2, C2> *baseVari
      = new internal::mdivide_left_spd_vv_vari<R1, C1, R2, C2>(A_ref, b);

  Eigen::Matrix<var, R1, C2> res(b.rows(), b.cols());
  res.vi() = Eigen::Map<matrix_vi>(&baseVari->variRefC_[0], b.rows(), b.cols());
  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd, false>(
          [](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }(A, b));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        //// (COMMENTED OUT 25 Nov, the same bypass the Codex review (refs -02 / -03) found in mdivide_left: this small
        ////  path, multiply(inverse_spd(A), b) for A up to 7 x 7 with a wide or held b, was reached through the dispatcher
        ////  before the named stop in the body; with it under #if 0 every large call reaches the named stop)
#if 0
        using nico_mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        bool nico_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stA = reinterpret_cast<const nico_mat_st_t&>(A);
          nico_held = nico_held || stA.nico_in_columns() || stA.nico_in_rows();
        }
        if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stB = reinterpret_cast<const nico_mat_st_t&>(b);
          nico_held = nico_held || stB.nico_in_columns() || stB.nico_in_rows();
        }
        if (A.rows() == A.cols() && A.cols() == b.rows() && A.rows() > 0 && A.rows() <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.rows() * A.rows())) && b.cols() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(b.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.cols()))) {
          return stan::math::multiply(stan::math::inverse_spd(A), b);
        }
#endif
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename EigMat1, typename EigMat2,
          require_eigen_matrix_base_vt<is_var, EigMat1> * = nullptr,
          require_eigen_matrix_base_vt<std::is_arithmetic, EigMat2> * = nullptr>
inline Eigen::Matrix<var, EigMat1::RowsAtCompileTime,
                     EigMat2::ColsAtCompileTime>
mdivide_left_spd(const EigMat1 &A, const EigMat2 &b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: a plain matrix of vars A and a plain column of numbers b: the same route,
  ////  functions/solve_of_a_column_through_a_factor_held_once.hpp)
  if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<var, -1, -1>>::value
                && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, 1>>::value
                    //// (cut MG2: stanc's data column, read in place as a plain one)
                    || std::is_same<std::decay_t<EigMat2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value)) {
    if (A.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
      check_multiplicable("mdivide_left_spd", "A", A, "b", b);
      check_symmetric("mdivide_left_spd", "A", A);
      check_not_nan("mdivide_left_spd", "A", A);
      return ::nico::chunked_functions::mdivide_left_spd_by_chunks<Eigen::Matrix<var, -1, 1>>(A, b);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<stan::math::var, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_spd", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
#endif

  constexpr int R1 = EigMat1::RowsAtCompileTime;
  constexpr int C1 = EigMat1::ColsAtCompileTime;
  constexpr int R2 = EigMat2::RowsAtCompileTime;
  constexpr int C2 = EigMat2::ColsAtCompileTime;
  static constexpr const char *function = "mdivide_left_spd";
  check_multiplicable(function, "A", A, "b", b);
  const auto &A_ref = to_ref(A);
  check_symmetric(function, "A", A_ref);
  check_not_nan(function, "A", A_ref);
  if (A.size() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_spd bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  // NOTE: this is not a memory leak, this vari is used in the
  // expression graph to evaluate the adjoint, but is not needed
  // for the returned matrix.  Memory will be cleaned up with the
  // arena allocator.
  internal::mdivide_left_spd_vd_vari<R1, C1, R2, C2> *baseVari
      = new internal::mdivide_left_spd_vd_vari<R1, C1, R2, C2>(A_ref, b);

  Eigen::Matrix<var, R1, C2> res(b.rows(), b.cols());
  res.vi() = Eigen::Map<matrix_vi>(&baseVari->variRefC_[0], b.rows(), b.cols());
  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd, false>(
          [](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }(A, b));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        //// (COMMENTED OUT 25 Nov, the same bypass the Codex review (refs -02 / -03) found in mdivide_left: this small
        ////  path, multiply(inverse_spd(A), b) for A up to 7 x 7 with a wide or held b, was reached through the dispatcher
        ////  before the named stop in the body; with it under #if 0 every large call reaches the named stop)
#if 0
        using nico_mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        bool nico_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stA = reinterpret_cast<const nico_mat_st_t&>(A);
          nico_held = nico_held || stA.nico_in_columns() || stA.nico_in_rows();
        }
        if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stB = reinterpret_cast<const nico_mat_st_t&>(b);
          nico_held = nico_held || stB.nico_in_columns() || stB.nico_in_rows();
        }
        if (A.rows() == A.cols() && A.cols() == b.rows() && A.rows() > 0 && A.rows() <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.rows() * A.rows())) && b.cols() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(b.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.cols()))) {
          return stan::math::multiply(stan::math::inverse_spd(A), b);
        }
#endif
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename EigMat1, typename EigMat2,
          require_eigen_matrix_base_vt<std::is_arithmetic, EigMat1> * = nullptr,
          require_eigen_matrix_base_vt<is_var, EigMat2> * = nullptr>
inline Eigen::Matrix<var, EigMat1::RowsAtCompileTime,
                     EigMat2::ColsAtCompileTime>
mdivide_left_spd(const EigMat1 &A, const EigMat2 &b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: a plain matrix of numbers A and a plain column of vars b: the same route,
  ////  functions/solve_of_a_column_through_a_factor_held_once.hpp)
  if constexpr ((std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value
                 //// (cut MG2: stanc's data matrix, read once into the factor's block as a plain one)
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                && std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<var, -1, 1>>::value) {
    if (A.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(b)) {
      check_multiplicable("mdivide_left_spd", "A", A, "b", b);
      check_symmetric("mdivide_left_spd", "A", A);
      check_not_nan("mdivide_left_spd", "A", A);
      return ::nico::chunked_functions::mdivide_left_spd_by_chunks<Eigen::Matrix<var, -1, 1>>(A, b);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<stan::math::var, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_spd", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
#endif

  constexpr int R1 = EigMat1::RowsAtCompileTime;
  constexpr int C1 = EigMat1::ColsAtCompileTime;
  constexpr int R2 = EigMat2::RowsAtCompileTime;
  constexpr int C2 = EigMat2::ColsAtCompileTime;
  static constexpr const char *function = "mdivide_left_spd";
  check_multiplicable(function, "A", A, "b", b);
  const auto &A_ref = to_ref(A);
  check_symmetric(function, "A", A_ref);
  check_not_nan(function, "A", A_ref);
  if (A.size() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_spd bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  // NOTE: this is not a memory leak, this vari is used in the
  // expression graph to evaluate the adjoint, but is not needed
  // for the returned matrix.  Memory will be cleaned up with the
  // arena allocator.
  internal::mdivide_left_spd_dv_vari<R1, C1, R2, C2> *baseVari
      = new internal::mdivide_left_spd_dv_vari<R1, C1, R2, C2>(A_ref, b);

  Eigen::Matrix<var, R1, C2> res(b.rows(), b.cols());
  res.vi() = Eigen::Map<matrix_vi>(&baseVari->variRefC_[0], b.rows(), b.cols());

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd, false>(
          [](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }(A, b));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        //// (COMMENTED OUT 25 Nov, the same bypass the Codex review (refs -02 / -03) found in mdivide_left: this small
        ////  path, multiply(inverse_spd(A), b) for A up to 7 x 7 with a wide or held b, was reached through the dispatcher
        ////  before the named stop in the body; with it under #if 0 every large call reaches the named stop)
#if 0
        using nico_mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        bool nico_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stA = reinterpret_cast<const nico_mat_st_t&>(A);
          nico_held = nico_held || stA.nico_in_columns() || stA.nico_in_rows();
        }
        if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stB = reinterpret_cast<const nico_mat_st_t&>(b);
          nico_held = nico_held || stB.nico_in_columns() || stB.nico_in_rows();
        }
        if (A.rows() == A.cols() && A.cols() == b.rows() && A.rows() > 0 && A.rows() <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.rows() * A.rows())) && b.cols() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(b.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.cols()))) {
          return stan::math::multiply(stan::math::inverse_spd(A), b);
        }
#endif
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the solution of the system Ax=B where A is symmetric positive
 * definite.
 *
 * This overload handles arguments where one of T1 or T2 are
 * `var_value<T>` where `T` is an Eigen type. The other type can
 * also be a `var_value` or it can be a matrix type that inherits
 * from EigenBase
 *
 * @tparam T1 type of the first matrix
 * @tparam T2 type of the right-hand side matrix or vector
 *
 * @param A Matrix.
 * @param B Right hand side matrix or vector.
 * @return x = A^-1 B, solution of the linear system.
 * @throws std::domain_error if A is not square or B does not have
 * as many rows as A has columns.
 */
template <typename T1, typename T2, require_all_matrix_t<T1, T2> * = nullptr,
          require_any_var_matrix_t<T1, T2> * = nullptr>
inline auto mdivide_left_spd(const T1 &A, const T2 &B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut MSV1: at the overload's top, before Stan's body and its named stop, as rev/fun/cbrt.hpp: B one column, A and
  ////  B each a var_value or a plain type; stock's checks in stock's order (check_multiplicable, check_symmetric and
  ////  check_not_nan on A.val() for a var_value, on A itself otherwise, nothing copied), then the LLT of A in the storage
  ////  made once and the column solved through it, functions/solve_of_a_column_through_a_factor_held_once.hpp, the
  ////  result a var_value over the solve's two stores; B of more than one column stops by name below)
  //// (cut MSV1 c, d766ab3d's tip: also stanc's data, a Map of a matrix or of a column of numbers, read in place)
  //// (cut MSV1 d, 849593e4's catch: the const Map too)
  constexpr bool nico_A_is_read_in_place = std::is_same<std::decay_t<T1>, plain_type_t<std::decay_t<T1>>>::value
                                           || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                           || std::is_same<std::decay_t<T1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value;
  constexpr bool nico_B_is_read_in_place = std::is_same<std::decay_t<T2>, plain_type_t<std::decay_t<T2>>>::value
                                           || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                                           || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value;
  if constexpr (nico_A_is_read_in_place && nico_B_is_read_in_place) {
    if (A.size() > 0 && B.cols() == 1
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
      check_multiplicable("mdivide_left_spd", "A", A, "B", B);
      if constexpr (is_var_matrix<T1>::value) {
        check_symmetric("mdivide_left_spd", "A", A.val());
        check_not_nan("mdivide_left_spd", "A", A.val());
      } else {
        check_symmetric("mdivide_left_spd", "A", A);
        check_not_nan("mdivide_left_spd", "A", A);
      }
      return ::nico::chunked_functions::mdivide_left_spd_by_chunks<var_value<plain_type_t<decltype(value_of(A) * value_of(B))>>>(A, B);
    }
  }
  //// (agent 089, 25 Nov: a var_value operand has no chunked route yet: Stan's own whole body never runs above
  ////  min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_spd", static_cast<long>(A.size() > B.size() ? A.size() : B.size()));
#endif

  using ret_val_type = plain_type_t<decltype(value_of(A) * value_of(B))>;
  using ret_type = var_value<ret_val_type>;

  if (A.size() == 0) {
    return ret_type(ret_val_type(0, B.cols()));
  }

  check_multiplicable("mdivide_left_spd", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_spd bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<var, T2>> arena_B = B;

    check_symmetric("mdivide_left_spd", "A", arena_A.val());
    check_not_nan("mdivide_left_spd", "A", arena_A.val());

    auto A_llt = arena_A.val().llt();

    check_pos_definite("mdivide_left_spd", "A", A_llt);

    arena_t<Eigen::Matrix<double, -1, -1>> arena_A_llt = A_llt.matrixL();
    arena_t<ret_type> res = A_llt.solve(arena_B.val());

    reverse_pass_callback([arena_A, arena_B, arena_A_llt, res]() mutable {
      promote_scalar_t<double, T2> adjB = res.adj();

      arena_A_llt.template triangularView<Eigen::Lower>().solveInPlace(adjB);
      arena_A_llt.template triangularView<Eigen::Lower>()
          .transpose()
          .solveInPlace(adjB);

      arena_A.adj() -= adjB * res.val_op().transpose();
      arena_B.adj() += adjB;
    });

    return ret_type(res);
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;

    check_symmetric("mdivide_left_spd", "A", arena_A.val());
    check_not_nan("mdivide_left_spd", "A", arena_A.val());

    auto A_llt = arena_A.val().llt();

    check_pos_definite("mdivide_left_spd", "A", A_llt);

    arena_t<Eigen::Matrix<double, -1, -1>> arena_A_llt = A_llt.matrixL();
    arena_t<ret_type> res = A_llt.solve(value_of(B));

    reverse_pass_callback([arena_A, arena_A_llt, res]() mutable {
      promote_scalar_t<double, T2> adjB = res.adj();

      arena_A_llt.template triangularView<Eigen::Lower>().solveInPlace(adjB);
      arena_A_llt.template triangularView<Eigen::Lower>()
          .transpose()
          .solveInPlace(adjB);

      arena_A.adj() -= adjB * res.val().transpose().eval();
    });

    return ret_type(res);
  } else {
    const auto &A_ref = to_ref(value_of(A));
    arena_t<promote_scalar_t<var, T2>> arena_B = B;

    check_symmetric("mdivide_left_spd", "A", A_ref);
    check_not_nan("mdivide_left_spd", "A", A_ref);

    auto A_llt = A_ref.llt();

    check_pos_definite("mdivide_left_spd", "A", A_llt);

    arena_t<Eigen::Matrix<double, -1, -1>> arena_A_llt = A_llt.matrixL();
    arena_t<ret_type> res = A_llt.solve(arena_B.val());

    reverse_pass_callback([arena_B, arena_A_llt, res]() mutable {
      promote_scalar_t<double, T2> adjB = res.adj();

      arena_A_llt.template triangularView<Eigen::Lower>().solveInPlace(adjB);
      arena_A_llt.template triangularView<Eigen::Lower>()
          .transpose()
          .solveInPlace(adjB);

      arena_B.adj() += adjB;
    });

    return ret_type(res);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_spd, false>(
          [](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_spd(nico_a...); }(A, B));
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
