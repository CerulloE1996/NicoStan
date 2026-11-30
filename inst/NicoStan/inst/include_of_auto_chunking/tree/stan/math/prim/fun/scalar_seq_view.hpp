#ifndef STAN_MATH_PRIM_FUN_SCALAR_SEQ_VIEW_HPP
#define STAN_MATH_PRIM_FUN_SCALAR_SEQ_VIEW_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_ref.hpp>
#endif
#include <type_traits>
#include <utility>

#ifdef NICOSTAN_AUTO_CHUNKING
namespace nico {
namespace auto_chunking {
inline bool bigger_than_min_of_50_and_chunk_size(const long elements);
inline bool buffers_go_on_the_arena();
inline double* numbers_in_storage_made_once(const long n);
//// (cut PB1: the numbers of the evaluation, which a loop chunk's flush gives back with its window)
inline double* numbers_of_the_evaluation(const long n);
}  // namespace auto_chunking
}  // namespace nico
#endif

namespace stan {
/**
 * scalar_seq_view provides a uniform sequence-like wrapper around either a
 * scalar or a sequence of scalars.
 *
 * @tparam C the container type; will be the scalar type if wrapping a scalar
 * @tparam T the scalar type
 */
template <typename C, typename = void>
class scalar_seq_view;

#ifdef NICOSTAN_AUTO_CHUNKING
template <typename C>
class scalar_seq_view<
    C, require_all_t<is_eigen_vector<C>,
                     bool_constant<!std::is_reference_v<ref_type_t<C>>
                                   && std::is_same_v<value_type_t<C>, double>>>> {
 public:
  template <typename T,
            typename = require_same_t<plain_type_t<T>, plain_type_t<C>>>
  explicit scalar_seq_view(T&& c)
      : own_(),
        c_(place_of_the_numbers(own_, c.rows(), c.cols()), c.rows(), c.cols()) {
    c_ = std::forward<T>(c);
  }
  scalar_seq_view(const scalar_seq_view&) = delete;
  scalar_seq_view& operator=(const scalar_seq_view&) = delete;

  inline auto operator[](size_t i) const { return c_.coeff(i); }

  inline auto size() const noexcept { return c_.size(); }

  inline const value_type_t<C>* data() const noexcept { return c_.data(); }
  inline value_type_t<C>* data() noexcept { return c_.data(); }

  template <typename T = C, require_st_arithmetic<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_.coeffRef(i);
  }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_.coeffRef(i).val();
  }

 private:
  static double* place_of_the_numbers(plain_type_t<C>& own,
                                      const Eigen::Index rows,
                                      const Eigen::Index cols) {
    const long n = static_cast<long>(rows * cols);
    if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(n)
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      //// (cut PB1: read only by the body that makes the view, so from the numbers of the
      ////  evaluation, given back with a loop chunk's window, never left to grow with the iterations)
      return ::nico::auto_chunking::numbers_of_the_evaluation(n);
    }
    own.resize(rows, cols);
    return own.data();
  }
  plain_type_t<C> own_;
  Eigen::Map<plain_type_t<C>> c_;
};

template <typename C>
class scalar_seq_view<
    C, require_all_t<is_eigen_vector<C>,
                     bool_constant<std::is_reference_v<ref_type_t<C>>
                                   || !std::is_same_v<value_type_t<C>, double>>>> {
#else
template <typename C>
class scalar_seq_view<C, require_eigen_vector_t<C>> {
#endif
 public:
  template <typename T,
            typename = require_same_t<plain_type_t<T>, plain_type_t<C>>>
#ifdef NICOSTAN_AUTO_CHUNKING
  explicit scalar_seq_view(T&& c) : c_(stan::math::to_ref(std::forward<T>(c))) {}
#else
  explicit scalar_seq_view(T&& c) : c_(std::forward<T>(c)) {}
#endif

  /**
   * Segfaults if out of bounds.
   * @param i index
   * @return the element at the specified position in the container
   */
  inline auto operator[](size_t i) const { return c_.coeff(i); }

  inline auto size() const noexcept { return c_.size(); }

  inline const value_type_t<C>* data() const noexcept { return c_.data(); }
  inline value_type_t<C>* data() noexcept { return c_.data(); }

  template <typename T = C, require_st_arithmetic<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_.coeffRef(i);
  }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_.coeffRef(i).val();
  }

 private:
  ref_type_t<C> c_;
};

template <typename C>
class scalar_seq_view<C, require_var_matrix_t<C>> {
 public:
  template <typename T,
            typename = require_same_t<plain_type_t<T>, plain_type_t<C>>>
  explicit scalar_seq_view(T&& c) : c_(std::forward<T>(c)) {}

  /**
   * Segfaults if out of bounds.
   * @param i index
   * @return the element at the specified position in the container
   */
  inline auto operator[](size_t i) const { return c_.coeff(i); }
  inline const auto* data() const noexcept { return c_.vi_; }
  inline auto* data() noexcept { return c_.vi_; }

  inline auto size() const noexcept { return c_.size(); }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline auto val(size_t i) const {
    return c_.val().coeff(i);
  }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline auto& val(size_t i) {
    return c_.val().coeffRef(i);
  }

 private:
  std::decay_t<C> c_;
};

template <typename C>
class scalar_seq_view<C, require_std_vector_t<C>> {
 public:
  template <typename T,
            typename = require_same_t<plain_type_t<T>, plain_type_t<C>>>
  explicit scalar_seq_view(T&& c) : c_(std::forward<T>(c)) {}

  /**
   * Segfaults if out of bounds.
   * @param i index
   * @return the element at the specified position in the container
   */
  inline auto operator[](size_t i) const { return c_[i]; }
  inline auto size() const noexcept { return c_.size(); }
  inline const auto* data() const noexcept { return c_.data(); }

  template <typename T = C, require_st_arithmetic<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_[i];
  }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_[i].val();
  }

 private:
  const C& c_;
};

template <typename C>
class scalar_seq_view<C, require_t<std::is_pointer<C>>> {
 public:
  template <typename T,
            typename = require_same_t<plain_type_t<T>, plain_type_t<C>>>
  explicit scalar_seq_view(const T& c) : c_(c) {}

  /**
   * Segfaults if out of bounds.
   * @param i index
   * @return the element at the specified position in the container
   */
  inline auto operator[](size_t i) const { return c_[i]; }
  inline auto size() const noexcept {
    static_assert(1, "Cannot Return Size of scalar_seq_view with pointer type");
  }
  inline const auto* data() const noexcept { return &c_[0]; }

  template <typename T = C, require_st_arithmetic<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_[i];
  }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return c_[i].val();
  }

 private:
  const C& c_;
};

/**
 * This specialization handles wrapping a scalar as if it were a sequence.
 *
 * @tparam T the scalar type
 */
template <typename C>
class scalar_seq_view<C, require_stan_scalar_t<C>> {
 public:
  explicit scalar_seq_view(const C& t) noexcept : t_(t) {}

  inline decltype(auto) operator[](int /* i */) const noexcept { return t_; }

  template <typename T = C, require_st_arithmetic<T>* = nullptr>
  inline decltype(auto) val(int /* i */) const noexcept {
    return t_;
  }

  template <typename T = C, require_st_autodiff<T>* = nullptr>
  inline decltype(auto) val(int /* i */) const noexcept {
    return t_.val();
  }

  static constexpr auto size() { return 1; }
  inline const auto* data() const noexcept { return &t_; }
  inline auto* data() noexcept { return &t_; }

 private:
  std::decay_t<C> t_;
};
}  // namespace stan
#endif
