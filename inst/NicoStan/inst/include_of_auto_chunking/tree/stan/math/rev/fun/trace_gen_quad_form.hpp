#ifndef STAN_MATH_REV_FUN_TRACE_GEN_QUAD_FORM_HPP
#define STAN_MATH_REV_FUN_TRACE_GEN_QUAD_FORM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_quad_form_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/trace_gen_quad_form.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <stan/math/rev/fun/sum.hpp>
#endif
#include <type_traits>

namespace stan {
namespace math {
namespace internal {

template <typename Td, int Rd, int Cd, typename Ta, int Ra, int Ca, typename Tb,
          int Rb, int Cb>
class trace_gen_quad_form_vari_alloc : public chainable_alloc {
 public:
  trace_gen_quad_form_vari_alloc(const Eigen::Matrix<Td, Rd, Cd>& D,
                                 const Eigen::Matrix<Ta, Ra, Ca>& A,
                                 const Eigen::Matrix<Tb, Rb, Cb>& B)
      : D_(D), A_(A), B_(B) {}

  double compute() {
    return trace_gen_quad_form(value_of(D_), value_of(A_), value_of(B_));
  }

  Eigen::Matrix<Td, Rd, Cd> D_;
  Eigen::Matrix<Ta, Ra, Ca> A_;
  Eigen::Matrix<Tb, Rb, Cb> B_;
};

template <typename Td, int Rd, int Cd, typename Ta, int Ra, int Ca, typename Tb,
          int Rb, int Cb>
class trace_gen_quad_form_vari : public vari {
 protected:
  static inline void computeAdjoints(double adj,
                                     const Eigen::Matrix<double, Rd, Cd>& D,
                                     const Eigen::Matrix<double, Ra, Ca>& A,
                                     const Eigen::Matrix<double, Rb, Cb>& B,
                                     Eigen::Matrix<var, Rd, Cd>* varD,
                                     Eigen::Matrix<var, Ra, Ca>* varA,
                                     Eigen::Matrix<var, Rb, Cb>* varB) {
    Eigen::Matrix<double, Ca, Cb> AtB;
    Eigen::Matrix<double, Ra, Cb> BD;
    if (varB || varA) {
      BD.noalias() = B * D;
    }
    if (varB || varD) {
      AtB.noalias() = A.transpose() * B;
    }

    if (varB) {
      (*varB).adj() += adj * (A * BD + AtB * D.transpose());
    }
    if (varA) {
      (*varA).adj() += adj * (B * BD.transpose());
    }
    if (varD) {
      (*varD).adj() += adj * (B.transpose() * AtB);
    }
  }

 public:
  explicit trace_gen_quad_form_vari(
      trace_gen_quad_form_vari_alloc<Td, Rd, Cd, Ta, Ra, Ca, Tb, Rb, Cb>* impl)
      : vari(impl->compute()), impl_(impl) {}

  virtual void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    computeAdjoints(adj_, value_of(impl_->D_), value_of(impl_->A_),
                    value_of(impl_->B_),
                    reinterpret_cast<Eigen::Matrix<var, Rd, Cd>*>(
                        std::is_same<Td, var>::value ? (&impl_->D_) : NULL),
                    reinterpret_cast<Eigen::Matrix<var, Ra, Ca>*>(
                        std::is_same<Ta, var>::value ? (&impl_->A_) : NULL),
                    reinterpret_cast<Eigen::Matrix<var, Rb, Cb>*>(
                        std::is_same<Tb, var>::value ? (&impl_->B_) : NULL));
  }

  trace_gen_quad_form_vari_alloc<Td, Rd, Cd, Ta, Ra, Ca, Tb, Rb, Cb>* impl_;
};
}  // namespace internal

template <typename Td, typename Ta, typename Tb,
          typename = require_any_var_t<value_type_t<Td>, value_type_t<Ta>,
                                       value_type_t<Tb>>,
          typename = require_all_eigen_t<Td, Ta, Tb>>
inline var trace_gen_quad_form(const Td& D, const Ta& A, const Tb& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of the M columns, trace_gen_quad_form_vari's own partials,
  ////  functions/trace_gen_quad_form.hpp; the vari's forward is prim's (B D^T) form)
  if (::nico::chunked_functions::trace_gen_quad_form_runs_by_chunks(D, A, B)) {
    return ::nico::chunked_functions::trace_gen_quad_form_by_chunks<stan::math::var, true>(D, A, B);
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_gen_quad_form",
                                                                static_cast<long>(D.size() + A.size() + B.size()));
#endif

  using Td_scal = value_type_t<Td>;
  using Ta_scal = value_type_t<Ta>;
  using Tb_scal = value_type_t<Tb>;
  constexpr int Rd = Td::RowsAtCompileTime;
  constexpr int Cd = Td::ColsAtCompileTime;
  constexpr int Ra = Ta::RowsAtCompileTime;
  constexpr int Ca = Ta::ColsAtCompileTime;
  constexpr int Rb = Tb::RowsAtCompileTime;
  constexpr int Cb = Tb::ColsAtCompileTime;
  check_square("trace_gen_quad_form", "A", A);
  check_square("trace_gen_quad_form", "D", D);
  check_multiplicable("trace_gen_quad_form", "A", A, "B", B);
  check_multiplicable("trace_gen_quad_form", "B", B, "D", D);

  auto* baseVari
      = new internal::trace_gen_quad_form_vari_alloc<Td_scal, Rd, Cd, Ta_scal,
                                                     Ra, Ca, Tb_scal, Rb, Cb>(
          D, A, B);

  return var(
      new internal::trace_gen_quad_form_vari<Td_scal, Rd, Cd, Ta_scal, Ra, Ca,
                                             Tb_scal, Rb, Cb>(baseVari));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(D), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form>(D, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form, false>(
          [](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }, D, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(D), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }(D, A, B));
    } else {
      //// (a matrix of numbers whatever its holder, a Matrix or the Map stanc hands a data matrix as)
      if constexpr ((std::is_same<std::decay_t<Td>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                     || std::is_same<std::decay_t<Td>, Eigen::Matrix<double, -1, -1>>::value
                     || std::is_same<std::decay_t<Td>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                     || std::is_same<std::decay_t<Td>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                    && (std::is_same<std::decay_t<Ta>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<Ta>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<Ta>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                        || std::is_same<std::decay_t<Ta>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                    && (std::is_same<std::decay_t<Tb>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<Tb>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<Tb>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                        || std::is_same<std::decay_t<Tb>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)) {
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
        const bool any_held = nico_is_held(D) || nico_is_held(A) || nico_is_held(B);
        if (A.rows() == A.cols() && D.rows() == D.cols() && A.cols() == B.rows() && B.cols() == D.rows()
            && B.rows() > 0 && B.cols() > 0
            && (((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.rows())) || any_held) && ::nico::auto_chunking::buffer_can_wait(B.rows()) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.rows())))
                || ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.cols())) || any_held) && ::nico::auto_chunking::buffer_can_wait(B.cols()) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.cols()))))) {
          return stan::math::sum(stan::math::elt_multiply(stan::math::multiply(B, stan::math::transpose(D)), stan::math::multiply(A, B)));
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
 * Return the trace of D times the quadratic form of B and A.
 * That is, `trace_gen_quad_form(D, A, B) = trace(D * B' * A * B).`
 *
 * This overload requires one of D, A, or B to be a `var_value<T>`
 * where `T` inherits from EigenBase
 *
 * @tparam TD type of first matrix argument
 * @tparam TA type of second matrix argument
 * @tparam TB type of third matrix argument
 *
 * @param D multiplier
 * @param A outside term in quadratic form
 * @param B inner term in quadratic form
 * @return trace(D * B' * A * B)
 * @throw std::domain_error if A or D is not square
 * @throw std::domain_error if A cannot be multiplied by B or B cannot
 * be multiplied by D.
 */
//// (the old helper of a fixed width of 32 for at most 7 rows of D, trace_gen_quad_form_chunked_impl, removed 25 Nov
////  with its one caller below: Stan's own body runs; the file before the edit:
////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
template <typename Td, typename Ta, typename Tb,
          require_any_var_matrix_t<Td, Ta, Tb>* = nullptr,
          require_all_matrix_t<Td, Ta, Tb>* = nullptr>
inline var trace_gen_quad_form(const Td& D, const Ta& A, const Tb& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of the M columns, the callbacks' own partials,
  ////  functions/trace_gen_quad_form.hpp; arena_BDT is B D^T in the branches below that write
  ////  arena_D(.val_op()).transpose() and B D in the three that do not (a var A alone, and a constant A with a var B),
  ////  so the chunked route forms it as the branch this call takes)
  {
    constexpr bool nico_A_var = !is_constant<Ta>::value;
    constexpr bool nico_B_var = !is_constant<Tb>::value;
    constexpr bool nico_D_var = !is_constant<Td>::value;
    constexpr bool nico_D_is_transposed
        = !((nico_A_var && !nico_B_var && !nico_D_var) || (!nico_A_var && nico_B_var));
    if (::nico::chunked_functions::trace_gen_quad_form_runs_by_chunks(D, A, B)) {
      return ::nico::chunked_functions::trace_gen_quad_form_by_chunks<stan::math::var, nico_D_is_transposed>(D, A, B);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace_gen_quad_form",
                                                                static_cast<long>(D.size() + A.size() + B.size()));
#endif

  check_square("trace_gen_quad_form", "A", A);
  check_square("trace_gen_quad_form", "D", D);
  check_multiplicable("trace_gen_quad_form", "A", A, "B", B);
  check_multiplicable("trace_gen_quad_form", "B", B, "D", D);

  //// (the old caller of the fixed-width helper removed 25 Nov; no fallback, his rules B03 / G04: what reaches Stan's
  ////  own body bigger than min(50, chunk_size) stops with the error naming it)
  //// (agent 102, 25 Nov: the stop of before, kept as a comment; stop_if_stans_whole_body_would_run above runs first)
  // #ifdef NICOSTAN_AUTO_CHUNKING
  //   ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //       "auto-chunking: trace_gen_quad_form of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks "
  //       "yet", static_cast<long>(D.size() + A.size() + B.size()));
  // #endif
  if (!is_constant<Ta>::value && !is_constant<Tb>::value
      && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    arena_t<promote_scalar_t<var, Ta>> arena_A = A;
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;

    auto arena_BDT = to_arena(arena_B.val_op() * arena_D.val_op().transpose());
    auto arena_AB = to_arena(arena_A.val_op() * arena_B.val_op());

    var res = (arena_BDT.transpose() * arena_AB).trace();

    reverse_pass_callback(
        [arena_A, arena_B, arena_D, arena_BDT, arena_AB, res]() mutable {
          double C_adj = res.adj();

          arena_A.adj() += C_adj * arena_BDT * arena_B.val_op().transpose();

          arena_B.adj() += C_adj
                           * (arena_AB * arena_D.val_op()
                              + arena_A.val_op().transpose() * arena_BDT);

          arena_D.adj() += C_adj * (arena_AB.transpose() * arena_B.val_op());
        });

    return res;
  } else if (!is_constant<Ta>::value && !is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    arena_t<promote_scalar_t<var, Ta>> arena_A = A;
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;

    auto arena_BDT = to_arena(arena_B.val_op() * arena_D.transpose());
    auto arena_AB = to_arena(arena_A.val_op() * arena_B.val_op());

    var res = (arena_BDT.transpose() * arena_AB).trace();

    reverse_pass_callback([arena_A, arena_B, arena_D, arena_BDT, arena_AB,
                           res]() mutable {
      double C_adj = res.adj();

      arena_A.adj() += C_adj * arena_BDT * arena_B.val_op().transpose();
      arena_B.adj()
          += C_adj
             * (arena_AB * arena_D + arena_A.val_op().transpose() * arena_BDT);
    });

    return res;
  } else if (!is_constant<Ta>::value && is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    arena_t<promote_scalar_t<var, Ta>> arena_A = A;
    arena_t<promote_scalar_t<double, Tb>> arena_B = value_of(B);

    auto arena_BDT = to_arena(arena_B.val_op() * arena_D.val_op().transpose());
    auto arena_AB = to_arena(arena_A.val_op() * arena_B.val_op());

    var res = (arena_BDT.transpose() * arena_A.val_op() * arena_B).trace();

    reverse_pass_callback(
        [arena_A, arena_B, arena_D, arena_BDT, arena_AB, res]() mutable {
          double C_adj = res.adj();

          arena_A.adj() += C_adj * arena_BDT * arena_B.transpose();
          arena_D.adj() += C_adj * arena_AB.transpose() * arena_B;
        });

    return res;
  } else if (!is_constant<Ta>::value && is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    arena_t<promote_scalar_t<var, Ta>> arena_A = A;
    arena_t<promote_scalar_t<double, Tb>> arena_B = value_of(B);

    auto arena_BDT = to_arena(arena_B * arena_D);

    var res = (arena_BDT.transpose() * arena_A.val_op() * arena_B).trace();

    reverse_pass_callback([arena_A, arena_B, arena_BDT, res]() mutable {
      arena_A.adj() += res.adj() * arena_BDT * arena_B.val_op().transpose();
    });

    return res;
  } else if (is_constant<Ta>::value && !is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    arena_t<promote_scalar_t<double, Ta>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;

    auto arena_AB = to_arena(arena_A * arena_B.val_op());
    auto arena_BDT = to_arena(arena_B.val_op() * arena_D.val_op());

    var res = (arena_BDT.transpose() * arena_AB).trace();

    reverse_pass_callback([arena_A, arena_B, arena_D, arena_AB, arena_BDT,
                           res]() mutable {
      double C_adj = res.adj();

      arena_B.adj()
          += C_adj
             * (arena_AB * arena_D.val_op() + arena_A.transpose() * arena_BDT);

      arena_D.adj() += C_adj * (arena_AB.transpose() * arena_B.val_op());
    });

    return res;
  } else if (is_constant<Ta>::value && !is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    arena_t<promote_scalar_t<double, Ta>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;

    auto arena_AB = to_arena(arena_A * arena_B.val_op());
    auto arena_BDT = to_arena(arena_B.val_op() * arena_D.val_op());

    var res = (arena_BDT.transpose() * arena_AB).trace();

    reverse_pass_callback(
        [arena_A, arena_B, arena_D, arena_AB, arena_BDT, res]() mutable {
          arena_B.adj() += res.adj()
                           * (arena_AB * arena_D.val_op()
                              + arena_A.val_op().transpose() * arena_BDT);
        });

    return res;
  } else if (is_constant<Ta>::value && is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    arena_t<promote_scalar_t<double, Ta>> arena_A = value_of(A);
    arena_t<promote_scalar_t<double, Tb>> arena_B = value_of(B);

    auto arena_AB = to_arena(arena_A * arena_B);

    var res = (arena_D.val_op() * arena_B.transpose() * arena_AB).trace();

    reverse_pass_callback([arena_AB, arena_B, arena_D, res]() mutable {
      arena_D.adj() += res.adj() * (arena_AB.transpose() * arena_B);
    });

    return res;
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(D), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form>(D, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace_gen_quad_form, false>(
          [](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }, D, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(D), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace_gen_quad_form(nico_a...); }(D, A, B));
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
