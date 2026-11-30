#ifndef STAN_MATH_REV_FUN_LDLT_FACTOR_HPP
#define STAN_MATH_REV_FUN_LDLT_FACTOR_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>

namespace stan {
namespace math {

/**
 * An LDLT_factor of an `Eigen::Matrix<var, -1, -1>`
 * with `alloc_in_arena = True` holds a copy of the input matrix and the LDLT
 * of its values, with all member variable allocations are done in the arena.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {
//// (the vars of a matrix of rows x cols: a block of the storage made once when bigger than min(50, chunk_size)
////  elements during an evaluation, else the arena)
template <typename P, typename S>
inline arena_t<P> ldlt_vars_placed_and_filled(const S& matrix) {
  static_assert(sizeof(typename P::Scalar) == sizeof(double), "a var fits in one number of the storage made once");
  //// (held at every size whilst an evaluation runs; inside a chunk a named stop; the arena only outside an evaluation)
  if (::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::inside_a_chunk()
      && !::nico::auto_chunking::buffers_go_on_the_arena()) {
    ::nico::auto_chunking::never_run_unchunked("LDLT_factor (its matrix of vars inside a chunk)",
                                               static_cast<long>(matrix.rows() * matrix.cols()));
  }
  if (::nico::auto_chunking::buffers_go_on_the_arena()) {
    Eigen::Map<P> place(reinterpret_cast<typename P::Scalar*>(::nico::auto_chunking::numbers_in_storage_made_once(
                            static_cast<long>(matrix.rows() * matrix.cols()))),
                        matrix.rows(),
                        matrix.cols());
    place = matrix;
    return arena_t<P>(place);
  }
  return arena_t<P>(matrix);
}
}  // namespace internal
#endif

template <typename T>
class LDLT_factor<T, require_eigen_matrix_dynamic_vt<is_var, T>> {
 private:
  arena_t<plain_type_t<T>> matrix_;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the LDLT of the values, its numbers held as the matrix's vars are)
  internal::ldlt_of_the_held_numbers<Eigen::Matrix<double, -1, -1>> ldlt_;
#else
  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> ldlt_;
#endif

 public:
  template <typename S,
            require_same_t<plain_type_t<T>, plain_type_t<S>>* = nullptr>
  explicit LDLT_factor(const S& matrix)
#ifdef NICOSTAN_AUTO_CHUNKING
      : matrix_(internal::ldlt_vars_placed_and_filled<plain_type_t<T>>(matrix)),
        ldlt_(matrix_.val()) {}
  LDLT_factor(const LDLT_factor&) = delete;
  LDLT_factor& operator=(const LDLT_factor&) = delete;
#else
      : matrix_(matrix), ldlt_(matrix.val().ldlt()) {}
#endif

  /**
   * Return a const reference to the underlying matrix
   */
  const auto& matrix() const noexcept { return matrix_; }

  /**
   * Return a const reference to the LDLT factor of the matrix values
   */
  const auto& ldlt() const noexcept { return ldlt_; }
};

/**
 * An LDLT_factor of a `var_value<Eigen::Matrix<double, -1, -1>>`
 * holds a copy of the input `var_value` and the LDLT of its values.
 */
template <typename T>
class LDLT_factor<T, require_var_matrix_t<T>> {
 private:
  std::decay_t<T> matrix_;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the LDLT of the values: its numbers in its own storage when no bigger than min(50, chunk_size) elements or
  ////  outside an evaluation; else in blocks of the storage made once)
  internal::ldlt_of_the_held_numbers<Eigen::Matrix<double, -1, -1>> ldlt_;
#else
  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> ldlt_;
#endif

 public:
  template <typename S,
            require_same_t<plain_type_t<T>, plain_type_t<S>>* = nullptr>
  explicit LDLT_factor(const S& matrix)
#ifdef NICOSTAN_AUTO_CHUNKING
      : matrix_(matrix), ldlt_(matrix.val()) {}
  LDLT_factor(const LDLT_factor&) = delete;
  LDLT_factor& operator=(const LDLT_factor&) = delete;
#else
      : matrix_(matrix), ldlt_(matrix.val().ldlt()) {}
#endif

  /**
   * Return a const reference the underlying `var_value`
   */
  const auto& matrix() const noexcept { return matrix_; }

  /**
   * Return a const reference to the LDLT factor of the matrix values
   */
  const auto& ldlt() const noexcept { return ldlt_; }
};

}  // namespace math
}  // namespace stan
#endif
