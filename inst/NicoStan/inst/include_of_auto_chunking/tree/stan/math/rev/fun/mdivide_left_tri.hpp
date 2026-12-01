#ifndef STAN_MATH_REV_FUN_MDIVIDE_LEFT_TRI_HPP
#define STAN_MATH_REV_FUN_MDIVIDE_LEFT_TRI_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_declared.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>

//// (the old fixed 32-column blocks of every overload, with their whole arena results made in the call, are gone
////  (25 Nov), copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov;
////  an operand of min(49, chunk_size) elements or more stops naming the call until a design trace passes review,
////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md, rules B03 / G04)

namespace stan {
namespace math {

namespace internal {
#ifdef NICOSTAN_AUTO_CHUNKING
template <Eigen::UpLoType TriView>
inline void tri_solve_col_small(const std::array<double, 48>& T_buf,
                                const std::array<double, 7>& inv_diag,
                                Eigen::Index K, double* x) {
  if constexpr (TriView == Eigen::Lower) {
    for (Eigen::Index i = 0; i < K; i++) {
      double s = x[i];
      for (Eigen::Index k = 0; k < i; k++) s -= T_buf[i + k * K] * x[k];
      x[i] = s * inv_diag[i];
    }
  } else {
    for (Eigen::Index i = K - 1; i >= 0; --i) {
      double s = x[i];
      for (Eigen::Index k = i + 1; k < K; k++) s -= T_buf[i + k * K] * x[k];
      x[i] = s * inv_diag[i];
    }
  }
}

template <Eigen::UpLoType TriView>
inline void tri_solve_T_col_small(const std::array<double, 48>& T_buf,
                                  const std::array<double, 7>& inv_diag,
                                  Eigen::Index K, double* y) {
  if constexpr (TriView == Eigen::Lower) {
    for (Eigen::Index i = K - 1; i >= 0; --i) {
      double s = y[i];
      for (Eigen::Index k = i + 1; k < K; k++) s -= T_buf[k + i * K] * y[k];
      y[i] = s * inv_diag[i];
    }
  } else {
    for (Eigen::Index i = 0; i < K; i++) {
      double s = y[i];
      for (Eigen::Index k = 0; k < i; k++) s -= T_buf[k + i * K] * y[k];
      y[i] = s * inv_diag[i];
    }
  }
}

//// (COMMENTED OUT 25 Nov: called only from the removed fixed 32-column blocks, and itself a fixed-width route (blocks
////  of 24 and 25 rows, vectors made in the call); kept here unchanged, never compiled)
#if 0
template <Eigen::UpLoType TriView, typename T1, typename T2>
inline bool nico_try_mdivide_left_tri_held(
    const T1& A, const T2& b,
    Eigen::Matrix<stan::math::var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>& out_res) {
  using v_t = stan::math::var_value<double>;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
  using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
  if constexpr ((TriView != Eigen::Lower && TriView != Eigen::Upper)
                || !std::is_same<std::decay_t<T1>, mat_t>::value
                || !(std::is_same<std::decay_t<T2>, vec_t>::value
                     || std::is_same<std::decay_t<T2>, mat_t>::value
                     || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                     || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, -1>>::value
                     //// (cut MG4: stanc's data column and data matrix, read in place by coeff)
                     || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                     || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
    return false;
  } else {
    const Eigen::Index n = A.rows();
    const Eigen::Index C = b.cols();
    if (n <= 0 || C <= 0 || !::nico::auto_chunking::buffers_go_on_the_arena()
        || !::nico::auto_chunking::more_than_one_chunk()
        || !::nico::auto_chunking::buffer_can_wait(n)
        || !::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
      return false;
    }
    const auto& a_st = reinterpret_cast<const mat_st_t&>(A);
    const bool a_in_cols = a_st.nico_in_columns();
    const bool a_in_rows = a_st.nico_in_rows();
    if (!a_in_cols && !a_in_rows) {
      return false;
    }
    const Eigen::Index S = (n > 65) ? n : 65;
    vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(S));
    if (!reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()) {
      return false;
    }
    auto get_b_col = [&](Eigen::Index j) -> vec_t {
      if constexpr (std::is_same<std::decay_t<T2>, vec_t>::value) {
        if (reinterpret_cast<const col_st_t&>(b).nico_holds_an_operation()) {
          return b;
        }
      } else if constexpr (std::is_same<std::decay_t<T2>, mat_t>::value) {
        const auto& b_st = reinterpret_cast<const mat_st_t&>(b);
        if (b_st.nico_in_columns()) {
          return col(b, static_cast<size_t>(j + 1));
        }
      }
      vec_t acc = z_full;
      for (Eigen::Index pos = 0; pos < n; pos += 24) {
        const Eigen::Index blk = (n - pos < 24) ? (n - pos) : 24;
        vec_t tile = ::nico::chunked_var::stans_own_body([&]() -> vec_t {
          vec_t t(blk);
          for (Eigen::Index k = 0; k < blk; k++) {
            if constexpr (std::is_same<std::decay_t<T2>, vec_t>::value
                          || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                          || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value) {
              t.coeffRef(k) = v_t(b.coeff(pos + k));
            } else {
              t.coeffRef(k) = v_t(b.coeff(pos + k, j));
            }
          }
          return t;
        });
        acc = append_row(acc, tile);
      }
      return tail(acc, static_cast<int>(n));
    };
    auto solve_one_col = [&](const vec_t& b_j) -> vec_t {
      if (!reinterpret_cast<const col_st_t&>(b_j).nico_holds_an_operation()) {
        return vec_t();
      }
      if (a_in_cols) {
        vec_t r = b_j;
        vec_t acc = z_full;
        if constexpr (TriView == Eigen::Lower) {
          for (Eigen::Index k0 = 0; k0 < n; k0 += 25) {
            const Eigen::Index blk = (n - k0 < 25) ? (n - k0) : 25;
            vec_t chunk_v = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(blk); });
            for (Eigen::Index q = 0; q < blk; q++) {
              const Eigen::Index k = k0 + q;
              vec_t col_k = col(A, static_cast<size_t>(k + 1));
              const v_t r_k = ::nico::auto_chunking::element_of_a_held_vector(r, k);
              const v_t d_k = ::nico::auto_chunking::element_of_a_held_vector(col_k, k);
              const v_t x_k = r_k / d_k;
              chunk_v.coeffRef(q) = x_k;
              if (k + 1 < n) {
                r = subtract(r, multiply(col_k, x_k));
              }
            }
            acc = append_row(acc, chunk_v);
          }
          return tail(acc, static_cast<int>(n));
        } else {
          for (Eigen::Index k_hi = n - 1; k_hi >= 0; k_hi -= 25) {
            const Eigen::Index blk = (k_hi + 1 < 25) ? (k_hi + 1) : 25;
            const Eigen::Index k_lo = k_hi - blk + 1;
            vec_t chunk_v = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(blk); });
            for (Eigen::Index k = k_hi; k >= k_lo; --k) {
              vec_t col_k = col(A, static_cast<size_t>(k + 1));
              const v_t r_k = ::nico::auto_chunking::element_of_a_held_vector(r, k);
              const v_t d_k = ::nico::auto_chunking::element_of_a_held_vector(col_k, k);
              const v_t x_k = r_k / d_k;
              chunk_v.coeffRef(k - k_lo) = x_k;
              if (k > 0) {
                r = subtract(r, multiply(col_k, x_k));
              }
            }
            acc = append_row(chunk_v, acc);
          }
          return head(acc, static_cast<int>(n));
        }
      } else {
        vec_t acc = z_full;
        if constexpr (TriView == Eigen::Lower) {
          for (Eigen::Index i0 = 0; i0 < n; i0 += 25) {
            const Eigen::Index blk = (n - i0 < 25) ? (n - i0) : 25;
            vec_t x_prev;
            if (i0 > 0) {
              x_prev = tail(acc, static_cast<int>(i0));
            }
            vec_t chunk_v = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(blk); });
            for (Eigen::Index q = 0; q < blk; q++) {
              const Eigen::Index i = i0 + q;
              vec_t row_i = to_vector(row(A, static_cast<size_t>(i + 1)));
              const v_t b_i = ::nico::auto_chunking::element_of_a_held_vector(b_j, i);
              const v_t d_i = ::nico::auto_chunking::element_of_a_held_vector(row_i, i);
              v_t s(0.0);
              if (i0 > 0) {
                s += dot_product(head(row_i, static_cast<int>(i0)), x_prev);
              }
              for (Eigen::Index p = 0; p < q; p++) {
                s += ::nico::auto_chunking::element_of_a_held_vector(row_i, i0 + p) * chunk_v.coeff(p);
              }
              chunk_v.coeffRef(q) = (b_i - s) / d_i;
            }
            acc = append_row(acc, chunk_v);
          }
          return tail(acc, static_cast<int>(n));
        } else {
          for (Eigen::Index i_hi = n - 1; i_hi >= 0; i_hi -= 25) {
            const Eigen::Index blk = (i_hi + 1 < 25) ? (i_hi + 1) : 25;
            const Eigen::Index i_lo = i_hi - blk + 1;
            const Eigen::Index n_after = n - 1 - i_hi;
            vec_t x_after;
            if (n_after > 0) {
              x_after = head(acc, static_cast<int>(n_after));
            }
            vec_t chunk_v = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(blk); });
            for (Eigen::Index i = i_hi; i >= i_lo; --i) {
              const Eigen::Index q = i - i_lo;
              vec_t row_i = to_vector(row(A, static_cast<size_t>(i + 1)));
              const v_t b_i = ::nico::auto_chunking::element_of_a_held_vector(b_j, i);
              const v_t d_i = ::nico::auto_chunking::element_of_a_held_vector(row_i, i);
              v_t s(0.0);
              if (n_after > 0) {
                s += dot_product(tail(row_i, static_cast<int>(n_after)), x_after);
              }
              for (Eigen::Index p = q + 1; p < blk; p++) {
                s += ::nico::auto_chunking::element_of_a_held_vector(row_i, i_lo + p) * chunk_v.coeff(p);
              }
              chunk_v.coeffRef(q) = (b_i - s) / d_i;
            }
            acc = append_row(chunk_v, acc);
          }
          return head(acc, static_cast<int>(n));
        }
      }
    };
    if constexpr (T2::ColsAtCompileTime == 1) {
      vec_t x_0 = solve_one_col(get_b_col(0));
      if (!reinterpret_cast<const col_st_t&>(x_0).nico_holds_an_operation()) {
        return false;
      }
      out_res = std::move(x_0);
      return true;
    } else {
      mat_t out;
      auto& out_st = reinterpret_cast<mat_st_t&>(out);
      bool out_init = false;
      for (Eigen::Index j = 0; j < C; j++) {
        vec_t x_j = solve_one_col(get_b_col(j));
        if (!reinterpret_cast<const col_st_t&>(x_j).nico_holds_an_operation()) {
          return false;
        }
        if (!out_init) {
          out_st.nico_wait(n, C);
          out_init = true;
        }
        const std::uintptr_t h = reinterpret_cast<const col_st_t&>(x_j).nico_operation();
        ::nico::auto_chunking::operation_is_shared(h);
        ::nico::auto_chunking::a_vector_holds_the_operation(h);
        out_st.nico_hold_the_column(j, h);
      }
      if (out_init) {
        out_res = std::move(out);
        return true;
      }
      return false;
    }
  }
}
#endif
#endif

template <Eigen::UpLoType TriView, int R1, int C1, int R2, int C2>
class mdivide_left_tri_vv_vari : public vari {
 public:
  int M_;  // A.rows() = A.cols() = B.rows()
  int N_;  // B.cols()
  double *A_;
  double *C_;
  vari **variRefA_;
  vari **variRefB_;
  vari **variRefC_;

  mdivide_left_tri_vv_vari(const Eigen::Matrix<var, R1, C1> &A,
                           const Eigen::Matrix<var, R2, C2> &B)
      : vari(0.0),
        M_(A.rows()),
        N_(B.cols()),
        A_(reinterpret_cast<double *>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(double) * A.rows()
                                                       * A.cols()))),
        C_(reinterpret_cast<double *>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(double) * B.rows()
                                                       * B.cols()))),
        variRefA_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * A.rows()
                                                       * (A.rows() + 1) / 2))),
        variRefB_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        variRefC_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))) {
    using Eigen::Map;

    size_t pos = 0;
    if (TriView == Eigen::Lower) {
      for (size_type j = 0; j < M_; j++) {
        for (size_type i = j; i < M_; i++) {
          variRefA_[pos++] = A(i, j).vi_;
        }
      }
    } else if (TriView == Eigen::Upper) {
      for (size_type j = 0; j < M_; j++) {
        for (size_type i = 0; i < j + 1; i++) {
          variRefA_[pos++] = A(i, j).vi_;
        }
      }
    }

    Map<matrix_d> c_map(C_, M_, N_);
    Map<matrix_d> a_map(A_, M_, M_);
    a_map = A.val();
    c_map = B.val();
    Map<matrix_vi>(variRefB_, M_, N_) = B.vi();

    c_map = a_map.template triangularView<TriView>().solve(c_map);

    Map<matrix_vi>(variRefC_, M_, N_)
        = c_map.unaryExpr([](double x) { return new vari(x, false); });
  }

  virtual void chain() {
    using Eigen::Map;
    matrix_d adjA;
    matrix_d adjB;

    adjB = Map<matrix_d>(A_, M_, M_)
               .template triangularView<TriView>()
               .transpose()
               .solve(Map<matrix_vi>(variRefC_, M_, N_).adj());
    adjA = -adjB * Map<matrix_d>(C_, M_, N_).transpose();

    size_t pos = 0;
    if (TriView == Eigen::Lower) {
      for (size_type j = 0; j < adjA.cols(); j++) {
        for (size_type i = j; i < adjA.rows(); i++) {
          variRefA_[pos++]->adj_ += adjA(i, j);
        }
      }
    } else if (TriView == Eigen::Upper) {
      for (size_type j = 0; j < adjA.cols(); j++) {
        for (size_type i = 0; i < j + 1; i++) {
          variRefA_[pos++]->adj_ += adjA(i, j);
        }
      }
    }
    Map<matrix_vi>(variRefB_, M_, N_).adj() += adjB;
  }
};

template <Eigen::UpLoType TriView, int R1, int C1, int R2, int C2>
class mdivide_left_tri_dv_vari : public vari {
 public:
  int M_;  // A.rows() = A.cols() = B.rows()
  int N_;  // B.cols()
  double *A_;
  double *C_;
  vari **variRefB_;
  vari **variRefC_;

  mdivide_left_tri_dv_vari(const Eigen::Matrix<double, R1, C1> &A,
                           const Eigen::Matrix<var, R2, C2> &B)
      : vari(0.0),
        M_(A.rows()),
        N_(B.cols()),
        A_(reinterpret_cast<double *>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(double) * A.rows()
                                                       * A.cols()))),
        C_(reinterpret_cast<double *>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(double) * B.rows()
                                                       * B.cols()))),
        variRefB_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))),
        variRefC_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))) {
    using Eigen::Map;

    Map<matrix_d>(A_, M_, M_) = A;
    Map<matrix_vi>(variRefB_, M_, N_) = B.vi();
    Map<matrix_d> c_map(C_, M_, N_);
    c_map = B.val();

    c_map = Map<matrix_d>(A_, M_, M_)
                .template triangularView<TriView>()
                .solve(c_map);

    Map<matrix_vi>(variRefC_, M_, N_)
        = c_map.unaryExpr([](double x) { return new vari(x, false); });
  }

  virtual void chain() {
    using Eigen::Map;

    Map<matrix_vi>(variRefB_, M_, N_).adj()
        += Map<matrix_d>(A_, M_, M_)
               .template triangularView<TriView>()
               .transpose()
               .solve(Map<matrix_vi>(variRefC_, M_, N_).adj());
  }
};

template <Eigen::UpLoType TriView, int R1, int C1, int R2, int C2>
class mdivide_left_tri_vd_vari : public vari {
 public:
  int M_;  // A.rows() = A.cols() = B.rows()
  int N_;  // B.cols()
  double *A_;
  double *C_;
  vari **variRefA_;
  vari **variRefC_;

  mdivide_left_tri_vd_vari(const Eigen::Matrix<var, R1, C1> &A,
                           const Eigen::Matrix<double, R2, C2> &B)
      : vari(0.0),
        M_(A.rows()),
        N_(B.cols()),
        A_(reinterpret_cast<double *>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(double) * A.rows()
                                                       * A.cols()))),
        C_(reinterpret_cast<double *>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(double) * B.rows()
                                                       * B.cols()))),
        variRefA_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * A.rows()
                                                       * (A.rows() + 1) / 2))),
        variRefC_(reinterpret_cast<vari **>(
            ChainableStack::instance_->memalloc_.alloc(sizeof(vari *) * B.rows()
                                                       * B.cols()))) {
    using Eigen::Map;
    using Eigen::Matrix;

    size_t pos = 0;
    if (TriView == Eigen::Lower) {
      for (size_type j = 0; j < M_; j++) {
        for (size_type i = j; i < M_; i++) {
          variRefA_[pos++] = A(i, j).vi_;
        }
      }
    } else if (TriView == Eigen::Upper) {
      for (size_type j = 0; j < M_; j++) {
        for (size_type i = 0; i < j + 1; i++) {
          variRefA_[pos++] = A(i, j).vi_;
        }
      }
    }
    Map<matrix_d> Ad(A_, M_, M_);
    Map<matrix_d> Cd(C_, M_, N_);
    Ad = A.val();

    Cd = Ad.template triangularView<TriView>().solve(B);

    Map<matrix_vi>(variRefC_, M_, N_)
        = Cd.unaryExpr([](double x) { return new vari(x, false); });
  }

  virtual void chain() {
    using Eigen::Map;
    using Eigen::Matrix;
    Matrix<double, R1, C1> adjA(M_, M_);
    Matrix<double, R1, C2> adjC(M_, N_);

    adjC = Map<matrix_vi>(variRefC_, M_, N_).adj();

    adjA.noalias()
        = -Map<Matrix<double, R1, C1>>(A_, M_, M_)
               .template triangularView<TriView>()
               .transpose()
               .solve(adjC
                      * Map<Matrix<double, R1, C2>>(C_, M_, N_).transpose());

    size_t pos = 0;
    if (TriView == Eigen::Lower) {
      for (size_type j = 0; j < adjA.cols(); j++) {
        for (size_type i = j; i < adjA.rows(); i++) {
          variRefA_[pos++]->adj_ += adjA(i, j);
        }
      }
    } else if (TriView == Eigen::Upper) {
      for (size_type j = 0; j < adjA.cols(); j++) {
        for (size_type i = 0; i < j + 1; i++) {
          variRefA_[pos++]->adj_ += adjA(i, j);
        }
      }
    }
  }
};
}  // namespace internal

template <Eigen::UpLoType TriView, typename T1, typename T2,
          require_all_eigen_vt<is_var, T1, T2> * = nullptr>
inline Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>
mdivide_left_tri(const T1 &A, const T2 &b) {
  check_square("mdivide_left_tri", "A", A);
  check_multiplicable("mdivide_left_tri", "A", A, "b", b);
  if (A.rows() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 052, 25 Nov: Lower, a plain matrix of vars and a plain column of vars: block forward substitution at the
  ////  calculator's chunk length, functions/mdivide_left_tri.hpp)
  //// (cut MLT4: also B a plain matrix of vars, its columns one after the other)
  if constexpr (TriView == Eigen::Lower
                && std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var, -1, -1>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
      return ::nico::chunked_functions::mdivide_left_tri_low_by_chunks<
          Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>>(A, b);
    }
  }
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_tri of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif

  // NOTE: this is not a memory leak, this vari is used in the
  // expression graph to evaluate the adjoint, but is not needed
  // for the returned matrix.  Memory will be cleaned up with the
  // arena allocator.
  auto *baseVari = new internal::mdivide_left_tri_vv_vari<
      TriView, T1::RowsAtCompileTime, T1::ColsAtCompileTime,
      T2::RowsAtCompileTime, T2::ColsAtCompileTime>(A, b);

  Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime> res(
      b.rows(), b.cols());
  res.vi()
      = Eigen::Map<matrix_vi>(&(baseVari->variRefC_[0]), b.rows(), b.cols());

  return res;
}
template <Eigen::UpLoType TriView, typename T1, typename T2,
          require_eigen_vt<std::is_arithmetic, T1> * = nullptr,
          require_eigen_vt<is_var, T2> * = nullptr>
inline Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>
mdivide_left_tri(const T1 &A, const T2 &b) {
  check_square("mdivide_left_tri", "A", A);
  check_multiplicable("mdivide_left_tri", "A", A, "b", b);
  if (A.rows() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut MLT3: Lower, a matrix of numbers, plain or stanc's data Map, and a plain column of vars: the vv column's route
  ////  above, functions/mdivide_left_tri.hpp; A is read in the forward only, and no adjoint goes to numbers)
  if constexpr (TriView == Eigen::Lower
                && (std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var, -1, -1>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
      return ::nico::chunked_functions::mdivide_left_tri_low_by_chunks<
          Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>>(A, b);
    }
  }
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_tri of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif

  // NOTE: this is not a memory leak, this vari is used in the
  // expression graph to evaluate the adjoint, but is not needed
  // for the returned matrix.  Memory will be cleaned up with the
  // arena allocator.
  auto *baseVari = new internal::mdivide_left_tri_dv_vari<
      TriView, T1::RowsAtCompileTime, T1::ColsAtCompileTime,
      T2::RowsAtCompileTime, T2::ColsAtCompileTime>(A, b);

  Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime> res(
      b.rows(), b.cols());
  res.vi()
      = Eigen::Map<matrix_vi>(&(baseVari->variRefC_[0]), b.rows(), b.cols());

  return res;
}
template <Eigen::UpLoType TriView, typename T1, typename T2,
          require_eigen_vt<is_var, T1> * = nullptr,
          require_eigen_vt<std::is_arithmetic, T2> * = nullptr>
inline Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>
mdivide_left_tri(const T1 &A, const T2 &b) {
  check_square("mdivide_left_tri", "A", A);
  check_multiplicable("mdivide_left_tri", "A", A, "b", b);
  if (A.rows() == 0) {
    return {0, b.cols()};
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut MG4b: Lower, a plain matrix of vars and a column of numbers, plain or stanc's data Map: the vars column's
  ////  route above, functions/mdivide_left_tri.hpp; b is read in the forward only, and no adjoint goes to numbers)
  if constexpr (TriView == Eigen::Lower
                && std::is_same<std::decay_t<T1>, Eigen::Matrix<var, -1, -1>>::value
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
      return ::nico::chunked_functions::mdivide_left_tri_low_by_chunks<
          Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime>>(A, b);
    }
  }
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_tri of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif

  // NOTE: this is not a memory leak, this vari is used in the
  // expression graph to evaluate the adjoint, but is not needed
  // for the returned matrix.  Memory will be cleaned up with the
  // arena allocator.
  auto *baseVari = new internal::mdivide_left_tri_vd_vari<
      TriView, T1::RowsAtCompileTime, T1::ColsAtCompileTime,
      T2::RowsAtCompileTime, T2::ColsAtCompileTime>(A, b);

  Eigen::Matrix<var, T1::RowsAtCompileTime, T2::ColsAtCompileTime> res(
      b.rows(), b.cols());
  res.vi()
      = Eigen::Map<matrix_vi>(&(baseVari->variRefC_[0]), b.rows(), b.cols());

  return res;
}

/**
 * Returns the solution of the system Ax=B when A is triangular.
 *
 * This overload handles arguments where one of T1 or T2 are
 * `var_value<T>` where `T` is an Eigen type. The other type can
 * also be a `var_value` or it can be a matrix type that inherits
 * from EigenBase
 *
 * @tparam TriView Specifies whether A is upper (Eigen::Upper)
 * or lower triangular (Eigen::Lower).
 * @tparam T1 type of the triangular matrix
 * @tparam T2 type of the right-hand side matrix or vector
 *
 * @param A Triangular matrix.
 * @param B Right hand side matrix or vector.
 * @return x = A^-1 B, solution of the linear system.
 * @throws std::domain_error if A is not square or B does not have
 * as many rows as A has columns.
 */
template <Eigen::UpLoType TriView, typename T1, typename T2,
          require_all_matrix_t<T1, T2> * = nullptr,
          require_any_var_matrix_t<T1, T2> * = nullptr>
inline auto mdivide_left_tri(const T1 &A, const T2 &B) {
  using ret_val_type = plain_type_t<decltype(value_of(A) * value_of(B))>;
  using ret_type = var_value<ret_val_type>;

  if (A.size() == 0) {
    return ret_type(ret_val_type(0, B.cols()));
  }

  check_square("mdivide_left_tri", "A", A);
  check_multiplicable("mdivide_left_tri", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut MLT5: Lower, any of its operands (a var_value, a plain matrix of numbers or of vars): the route of the plain
  ////  overloads above, functions/mdivide_left_tri.hpp, its result a var_value over x's two stores)
  if constexpr (TriView == Eigen::Lower) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
      return ::nico::chunked_functions::mdivide_left_tri_low_by_chunks<ret_type>(A, B);
    }
  }
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left_tri of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif

  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    auto arena_A_val = to_arena(arena_A.val());

    arena_t<ret_type> res
        = arena_A_val.template triangularView<TriView>().solve(arena_B.val());

    reverse_pass_callback([arena_A, arena_B, arena_A_val, res]() mutable {
      promote_scalar_t<double, T2> adjB
          = arena_A_val.template triangularView<TriView>().transpose().solve(
              res.adj());

      arena_B.adj() += adjB;
      arena_A.adj() -= (adjB * res.val().transpose().eval())
                           .template triangularView<TriView>();
    });

    return ret_type(res);
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    auto arena_A_val = to_arena(arena_A.val());

    arena_t<ret_type> res
        = arena_A_val.template triangularView<TriView>().solve(value_of(B));

    reverse_pass_callback([arena_A, arena_A_val, res]() mutable {
      promote_scalar_t<double, T2> adjB
          = arena_A_val.template triangularView<TriView>().transpose().solve(
              res.adj());

      arena_A.adj() -= (adjB * res.val().transpose().eval())
                           .template triangularView<TriView>();
    });

    return ret_type(res);
  } else {
    arena_t<promote_scalar_t<double, T1>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, T2>> arena_B = B;

    arena_t<ret_type> res
        = arena_A.template triangularView<TriView>().solve(arena_B.val());

    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      promote_scalar_t<double, T2> adjB
          = arena_A.template triangularView<TriView>().transpose().solve(
              res.adj());

      arena_B.adj() += adjB;
    });

    return ret_type(res);
  }
}

}  // namespace math
}  // namespace stan
#endif
