#ifndef STAN_MATH_REV_FUN_HYPERGEOMETRIC_PFQ_HPP
#define STAN_MATH_REV_FUN_HYPERGEOMETRIC_PFQ_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/hypergeometric_pFq_declared.hpp>
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/grad_pFq.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>

namespace stan {
namespace math {

/**
 * Returns the generalized hypergeometric function (pFq) applied to the
 * input arguments.
 *
 * @tparam Ta Type of Eigen vector with scalar type var or arithmetic
 * @tparam Tb Type of Eigen vector with scalar type var or arithmetic
 * @tparam Tz Scalar of type var or arithmetic
 * @param[in] a Vector of 'a' arguments (of length p)
 * @param[in] b Vector of 'b' arguments (of length q)
 * @param[in] z Scalar z argument
 * @return Generalized hypergeometric function
 */
template <typename Ta, typename Tb, typename Tz,
          bool grad_a = !is_constant<Ta>::value,
          bool grad_b = !is_constant<Tb>::value,
          bool grad_z = !is_constant<Tz>::value,
          require_all_vector_t<Ta, Tb>* = nullptr,
          require_return_type_t<is_var, Ta, Tb, Tz>* = nullptr>
inline stan::math::var hypergeometric_pFq(Ta&& a, Tb&& b, Tz&& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 104: a and b plain columns of numbers or vars, z a number or a var, above min(50, chunk_size) elements:
  ////  Stan's own value and Stan's own grad_pFq partials, a's and b's vectors in the store of the evaluation, each step
  ////  of the series chunk by chunk (functions/hypergeometric_pFq.hpp))
  // //// (a and b are the p + q parameters of one series, each of its terms a product over all of them, so no chunk of
  // ////  rows exists; Stan's own whole body, with its to_arena copies of a and b below, never runs above
  // ////  min(50, chunk_size) parameters)
  {
    using nico_a_t = std::decay_t<Ta>;
    using nico_b_t = std::decay_t<Tb>;
    using nico_z_t = std::decay_t<Tz>;
    if constexpr ((std::is_same<nico_a_t, Eigen::Matrix<double, -1, 1>>::value
                   || std::is_same<nico_a_t, Eigen::Matrix<stan::math::var, -1, 1>>::value)
                  && (std::is_same<nico_b_t, Eigen::Matrix<double, -1, 1>>::value
                      || std::is_same<nico_b_t, Eigen::Matrix<stan::math::var, -1, 1>>::value)
                  && (std::is_arithmetic<nico_z_t>::value || std::is_same<nico_z_t, stan::math::var>::value)) {
      if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a.size()) + static_cast<long>(b.size()))
          && ::nico::chunked_functions::rows_are_read_by_chunks(a)
          && ::nico::chunked_functions::rows_are_read_by_chunks(b)) {
        return ::nico::chunked_functions::hypergeometric_pFq_by_chunks(a, b, z);
      }
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "hypergeometric_pFq", ::nico::chunked_functions::elements_of_an_operand(a)
                                + ::nico::chunked_functions::elements_of_an_operand(b));
#endif
  auto&& arena_a = to_arena(as_column_vector_or_scalar(std::forward<Ta>(a)));
  auto&& arena_b = to_arena(as_column_vector_or_scalar(std::forward<Tb>(b)));
  auto pfq_val = hypergeometric_pFq(arena_a.val(), arena_b.val(), value_of(z));
  return make_callback_var(
      pfq_val, [arena_a, arena_b, z, pfq_val](auto& vi) mutable {
#ifdef NICOSTAN_AUTO_CHUNKING
        const double g = vi.adj();
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
        //// (the gradients wrt a and b, at every size: one carve of the storage made once, p + q numbers, given back
        ////  after the adjoint updates, so the store never grows with the calls)
        const long numbers_of_the_carve = static_cast<long>(arena_a.size() + arena_b.size());
        double* const carve = ::nico::auto_chunking::numbers_in_storage_made_once(numbers_of_the_carve);
        Eigen::Map<Eigen::Matrix<double, -1, 1>> grad_of_a(carve, arena_a.size());
        Eigen::Map<Eigen::Matrix<double, -1, 1>> grad_of_b(carve + arena_a.size(), arena_b.size());
        double grad_of_z = 0.0;
        internal::grad_pFq_into<grad_a, grad_b, grad_z>(grad_of_a,
                                                        grad_of_b,
                                                        grad_of_z,
                                                        pfq_val,
                                                        arena_a.val(),
                                                        arena_b.val(),
                                                        value_of(z),
                                                        1e-14,
                                                        1000000);
        auto grad_tuple = std::forward_as_tuple(grad_of_a, grad_of_b, grad_of_z);
#else
        auto grad_tuple = grad_pFq<grad_a, grad_b, grad_z>(
            pfq_val, arena_a.val(), arena_b.val(), value_of(z));
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
        //// (Stan's own adjoint updates, on each chunk of the calculator's chunks (for_each_chunk, chunk_size_of) of a
        ////  and of b; in place, nothing made)
        if (::nico::auto_chunking::more_than_one_chunk()) {
          if constexpr (grad_a) {
            const auto& ga = std::get<0>(grad_tuple);
            //// (element by element through the adjoint view, as Stan's own body writes it: a segment of the view is
            ////  not a view of the adjoints, which live in each var's vari, not inside the var)
            ::nico::auto_chunking::for_each_chunk(static_cast<long>(arena_a.size()), [&](const long s, const long len) {
              for (long k = s; k < s + len; k++) {
                arena_a.adj().coeffRef(k) += g * ga.coeff(k);
              }
            });
          }
          if constexpr (grad_b) {
            const auto& gb = std::get<1>(grad_tuple);
            ::nico::auto_chunking::for_each_chunk(static_cast<long>(arena_b.size()), [&](const long s, const long len) {
              for (long k = s; k < s + len; k++) {
                arena_b.adj().coeffRef(k) += g * gb.coeff(k);
              }
            });
          }
        } else {
          if constexpr (grad_a) {
            arena_a.adj() += vi.adj() * std::get<0>(grad_tuple);
          }
          if constexpr (grad_b) {
            arena_b.adj() += vi.adj() * std::get<1>(grad_tuple);
          }
        }
        ::nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(carve, numbers_of_the_carve);
#else
        if constexpr (grad_a) {
          arena_a.adj() += vi.adj() * std::get<0>(grad_tuple);
        }
        if constexpr (grad_b) {
          arena_b.adj() += vi.adj() * std::get<1>(grad_tuple);
        }
#endif
        if constexpr (grad_z) {
          z.adj() += vi.adj() * std::get<2>(grad_tuple);
        }
      });
}
}  // namespace math
}  // namespace stan
#endif
