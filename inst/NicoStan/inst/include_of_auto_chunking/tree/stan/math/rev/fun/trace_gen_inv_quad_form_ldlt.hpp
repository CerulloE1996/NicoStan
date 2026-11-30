#ifndef STAN_MATH_REV_FUN_TRACE_GEN_INV_QUAD_FORM_LDLT_HPP
#define STAN_MATH_REV_FUN_TRACE_GEN_INV_QUAD_FORM_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_inv_quad_form_ldlt_declared.hpp>
#include <array>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/trace_inv_quad_form_ldlt.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/trace_gen_inv_quad_form_ldlt.hpp>
#include <type_traits>

namespace stan {
namespace math {

/**
 * Compute the trace of an inverse quadratic form premultiplied by a
 * square matrix. This computes
 *       trace(D B^T A^-1 B)
 * where D is a square matrix and the LDLT_factor of A is provided.
 *
 * @tparam Td type of the first matrix
 * @tparam Ta type of matrix in the LDLT_factor
 * @tparam Tb type of the second matrix
 *
 * @param D a square matrix
 * @param A an LDLT_factor
 * @param B a matrix
 * @return The trace of the inverse quadratic form.
 */
template <typename Td, typename Ta, typename Tb,
          require_not_col_vector_t<Td>* = nullptr,
          require_all_matrix_t<Td, Ta, Tb>* = nullptr,
          require_any_st_var<Td, Ta, Tb>* = nullptr>
inline var trace_gen_inv_quad_form_ldlt(const Td& D, LDLT_factor<Ta>& A,
                                        const Tb& B) {
  check_square("trace_gen_inv_quad_form_ldlt", "D", D);
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "A", A.matrix(), "B", B);
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "B", B, "D", D);

  if (D.size() == 0 || A.matrix().size() == 0) {
    return 0;
  }
  //// (the old route for at most 7 rows of A and 7 columns of B, one code shape, removed 25 Nov: the value check of
  ////  fixed_width_part_3 found its value and gradients differ from real stock (stock -0.0931537 vs -0.2277762 at
  ////  n = 1000, case fw3_trace_gen_inv_quad_form_ldlt_matrix_D); the file before the edit:
  ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov. No fallback, his rules B03 / G04: what
  ////  reaches Stan's own body below bigger than min(50, chunk_size) stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of the M columns through the factor held once, stock's own
  ////  partials, functions/trace_gen_inv_quad_form_ldlt.hpp)
  if (::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_runs_by_chunks(D, A, B)) {
    return ::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_by_chunks<stan::math::var>(D, A, B);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  of before kept as a comment)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "trace_gen_inv_quad_form_ldlt", static_cast<long>(D.size() + A.matrix().size() + B.size()));
  // ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //     "auto-chunking: trace_gen_inv_quad_form_ldlt with a matrix D bigger than min(50, chunk_size) cannot run by "
  //     "chunks yet", static_cast<long>(D.size() + A.matrix().size() + B.size()));
#endif

  if (!is_constant<Ta>::value && !is_constant<Tb>::value
      && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));
    auto BTAsolveB = to_arena(arena_B.val_op().transpose() * AsolveB);

    var res = (arena_D.val() * BTAsolveB).trace();

    reverse_pass_callback(
        [arena_A, BTAsolveB, AsolveB, arena_B, arena_D, res]() mutable {
          double C_adj = res.adj();

          arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().transpose()
                           * AsolveB.transpose();
          arena_B.adj() += C_adj * AsolveB
                           * (arena_D.val_op() + arena_D.val_op().transpose());
          arena_D.adj() += C_adj * BTAsolveB;
        });

    return res;
  } else if (!is_constant<Ta>::value && !is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));

    var res = (arena_D * arena_B.val_op().transpose() * AsolveB).trace();

    reverse_pass_callback([arena_A, AsolveB, arena_B, arena_D, res]() mutable {
      double C_adj = res.adj();

      arena_A.adj()
          -= C_adj * AsolveB * arena_D.transpose() * AsolveB.transpose();
      arena_B.adj() += C_adj * AsolveB * (arena_D + arena_D.transpose());
    });

    return res;
  } else if (!is_constant<Ta>::value && is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    const auto& B_ref = to_ref(B);
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto AsolveB = to_arena(A.ldlt().solve(value_of(B_ref)));
    auto BTAsolveB = to_arena(value_of(B_ref).transpose() * AsolveB);

    var res = (arena_D.val() * BTAsolveB).trace();

    reverse_pass_callback(
        [arena_A, BTAsolveB, AsolveB, arena_D, res]() mutable {
          double C_adj = res.adj();

          arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().transpose()
                           * AsolveB.transpose();
          arena_D.adj() += C_adj * BTAsolveB;
        });

    return res;
  } else if (!is_constant<Ta>::value && is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    const auto& B_ref = to_ref(B);
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    auto AsolveB = to_arena(A.ldlt().solve(value_of(B_ref)));

    var res = (arena_D * value_of(B_ref).transpose() * AsolveB).trace();

    reverse_pass_callback([arena_A, AsolveB, arena_D, res]() mutable {
      double C_adj = res.adj();

      arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().transpose()
                       * AsolveB.transpose();
    });

    return res;
  } else if (is_constant<Ta>::value && !is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));
    auto BTAsolveB = to_arena(arena_B.val_op().transpose() * AsolveB);

    var res = (arena_D.val() * BTAsolveB).trace();

    reverse_pass_callback(
        [BTAsolveB, AsolveB, arena_B, arena_D, res]() mutable {
          double C_adj = res.adj();

          arena_B.adj() += C_adj * AsolveB
                           * (arena_D.val_op() + arena_D.val_op().transpose());
          arena_D.adj() += C_adj * BTAsolveB;
        });

    return res;
  } else if (is_constant<Ta>::value && !is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));

    var res = (arena_D * arena_B.val_op().transpose() * AsolveB).trace();

    reverse_pass_callback([AsolveB, arena_B, arena_D, res]() mutable {
      arena_B.adj() += res.adj() * AsolveB * (arena_D + arena_D.transpose());
    });

    return res;
  } else if (is_constant<Ta>::value && is_constant<Tb>::value
             && !is_constant<Td>::value) {
    const auto& B_ref = to_ref(B);
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto BTAsolveB = to_arena(value_of(B_ref).transpose()
                              * A.ldlt().solve(value_of(B_ref)));

    var res = (arena_D.val() * BTAsolveB).trace();

    reverse_pass_callback([BTAsolveB, arena_D, res]() mutable {
      arena_D.adj() += res.adj() * BTAsolveB;
    });

    return res;
  }
}

/**
 * Compute the trace of an inverse quadratic form.  I.E., this computes
 *       `trace(diag(D) B^T A^-1 B)`
 * where D is the diagonal of a diagonal matrix (`diag(D)` is the diagonal
 * matrix itself) and the LDLT_factor of A is provided.
 *
 * @tparam Td type of the diagonal of first matrix
 * @tparam Ta type of matrix in the LDLT_factor
 * @tparam Tb type of the B matrix
 *
 * @param D diagonal of multiplier
 * @param A LDLT_factor
 * @param B inner term in quadratic form
 * @return trace(diag(D) * B^T * A^-1 * B)
 * @throw std::domain_error if A cannot be multiplied by B or B cannot
 * be multiplied by diag(D).
 */
template <typename Td, typename Ta, typename Tb,
          require_col_vector_t<Td>* = nullptr,
          require_all_matrix_t<Ta, Tb>* = nullptr,
          require_any_st_var<Td, Ta, Tb>* = nullptr>
inline var trace_gen_inv_quad_form_ldlt(const Td& D, const LDLT_factor<Ta>& A,
                                        const Tb& B) {
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "A", A.matrix(), "B", B);
  check_multiplicable("trace_gen_inv_quad_form_ldlt", "B", B, "D", D);

  if (D.size() == 0 || A.matrix().size() == 0) {
    return 0;
  }
  //// (the old route of a fixed width of 32 for at most 7 rows of A removed 25 Nov: Stan's own body below; the file
  ////  before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: what reaches Stan's own body bigger than min(50,
  ////  chunk_size) stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 102, 25 Nov: Stan's own body block by block of the M columns through the factor held once, stock's own
  ////  partials, functions/trace_gen_inv_quad_form_ldlt.hpp)
  if (::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_runs_by_chunks(D, A, B)) {
    return ::nico::chunked_functions::trace_gen_inv_quad_form_ldlt_by_chunks<stan::math::var>(D, A, B);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  of before kept as a comment)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "trace_gen_inv_quad_form_ldlt", static_cast<long>(D.size() + A.matrix().size() + B.size()));
  // ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //     "auto-chunking: trace_gen_inv_quad_form_ldlt with a vector D bigger than min(50, chunk_size) cannot run by "
  //     "chunks yet", static_cast<long>(D.size() + A.matrix().size() + B.size()));
#endif

  if (!is_constant<Ta>::value && !is_constant<Tb>::value
      && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));
    auto BTAsolveB = to_arena(arena_B.val_op().transpose() * AsolveB);

    var res = (arena_D.val().asDiagonal() * BTAsolveB).trace();

    reverse_pass_callback(
        [arena_A, BTAsolveB, AsolveB, arena_B, arena_D, res]() mutable {
          double C_adj = res.adj();

          arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().asDiagonal()
                           * AsolveB.transpose();
          arena_B.adj() += C_adj * AsolveB * 2 * arena_D.val_op().asDiagonal();
          arena_D.adj() += C_adj * BTAsolveB.diagonal();
        });

    return res;
  } else if (!is_constant<Ta>::value && !is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));

    var res = (arena_D.asDiagonal() * arena_B.val_op().transpose() * AsolveB)
                  .trace();

    reverse_pass_callback([arena_A, AsolveB, arena_B, arena_D, res]() mutable {
      double C_adj = res.adj();

      arena_A.adj()
          -= C_adj * AsolveB * arena_D.asDiagonal() * AsolveB.transpose();
      arena_B.adj() += C_adj * AsolveB * 2 * arena_D.asDiagonal();
    });

    return res;
  } else if (!is_constant<Ta>::value && is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    const auto& B_ref = to_ref(B);
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto AsolveB = to_arena(A.ldlt().solve(value_of(B_ref)));
    auto BTAsolveB = to_arena(value_of(B_ref).transpose() * AsolveB);

    var res = (arena_D.val().asDiagonal() * BTAsolveB).trace();

    reverse_pass_callback(
        [arena_A, BTAsolveB, AsolveB, arena_D, res]() mutable {
          double C_adj = res.adj();

          arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().asDiagonal()
                           * AsolveB.transpose();
          arena_D.adj() += C_adj * BTAsolveB.diagonal();
        });

    return res;
  } else if (!is_constant<Ta>::value && is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Ta>> arena_A = A.matrix();
    const auto& B_ref = to_ref(B);
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    auto AsolveB = to_arena(A.ldlt().solve(value_of(B_ref)));

    var res = (arena_D.asDiagonal() * value_of(B_ref).transpose() * AsolveB)
                  .trace();

    reverse_pass_callback([arena_A, AsolveB, arena_D, res]() mutable {
      double C_adj = res.adj();

      arena_A.adj() -= C_adj * AsolveB * arena_D.val_op().asDiagonal()
                       * AsolveB.transpose();
    });

    return res;
  } else if (is_constant<Ta>::value && !is_constant<Tb>::value
             && !is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));
    auto BTAsolveB = to_arena(arena_B.val_op().transpose() * AsolveB);

    var res = (arena_D.val().asDiagonal() * BTAsolveB).trace();

    reverse_pass_callback(
        [BTAsolveB, AsolveB, arena_B, arena_D, res]() mutable {
          double C_adj = res.adj();

          arena_B.adj() += C_adj * AsolveB * 2 * arena_D.val_op().asDiagonal();
          arena_D.adj() += C_adj * BTAsolveB.diagonal();
        });

    return res;
  } else if (is_constant<Ta>::value && !is_constant<Tb>::value
             && is_constant<Td>::value) {
    arena_t<promote_scalar_t<var, Tb>> arena_B = B;
    arena_t<promote_scalar_t<double, Td>> arena_D = value_of(D);
    auto AsolveB = to_arena(A.ldlt().solve(arena_B.val()));

    var res = (arena_D.asDiagonal() * arena_B.val_op().transpose() * AsolveB)
                  .trace();

    reverse_pass_callback([AsolveB, arena_B, arena_D, res]() mutable {
      arena_B.adj() += res.adj() * AsolveB * 2 * arena_D.asDiagonal();
    });

    return res;
  } else if (is_constant<Ta>::value && is_constant<Tb>::value
             && !is_constant<Td>::value) {
    const auto& B_ref = to_ref(B);
    arena_t<promote_scalar_t<var, Td>> arena_D = D;
    auto BTAsolveB = to_arena(value_of(B_ref).transpose()
                              * A.ldlt().solve(value_of(B_ref)));

    var res = (arena_D.val().asDiagonal() * BTAsolveB).trace();

    reverse_pass_callback([BTAsolveB, arena_D, res]() mutable {
      arena_D.adj() += res.adj() * BTAsolveB.diagonal();
    });

    return res;
  }
}

}  // namespace math
}  // namespace stan
#endif
