#ifndef STAN_MATH_PRIM_FUN_VECTOR_SEQ_VIEW_HPP
#define STAN_MATH_PRIM_FUN_VECTOR_SEQ_VIEW_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_ref.hpp>
#endif
#include <vector>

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
 * This class provides a low-cost wrapper for situations where you either need
 * an Eigen Vector or RowVector or a std::vector of them and you want to be
 * agnostic between those two options. This is similar to scalar_seq_view but
 * instead of being a sequence-like view over a scalar or seq of scalars, it's
 * a sequence-like view over a Vector or seq of Vectors. Notably this version
 * only allows std::vectors as the outer container type, since we would have
 * difficulty figuring out which contained type was the container otherwise.
 *
 * @tparam T the wrapped type, either a Vector or std::vector of them.
 */
template <typename T, typename = void>
class vector_seq_view;

/**
 * This class provides a low-cost wrapper for situations where you either need
 * an Eigen Vector or RowVector or a std::vector of them and you want to be
 * agnostic between those two options. This is similar to scalar_seq_view but
 * instead of being a sequence-like view over a scalar or seq of scalars, it's
 * a sequence-like view over a Vector or seq of Vectors. Notably this version
 * only allows std::vectors as the outer container type, since we would have
 * difficulty figuring out which contained type was the container otherwise.
 *
 * @tparam T the type of the underlying Vector
 */
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T>
class vector_seq_view<
    T, require_all_t<is_matrix<T>,
                     bool_constant<!std::is_reference_v<ref_type_t<T>>
                                   && std::is_same_v<value_type_t<T>, double>>>> {
 public:
  explicit vector_seq_view(const T& m)
      : own_(),
        m_(place_of_the_numbers(own_, m.rows(), m.cols()), m.rows(), m.cols()) {
    m_ = m;
  }
  vector_seq_view(const vector_seq_view&) = delete;
  vector_seq_view& operator=(const vector_seq_view&) = delete;
  static constexpr auto size() { return 1; }
  inline const auto& operator[](size_t /* i */) const noexcept { return m_; }

  template <typename C = T, require_st_arithmetic<C>* = nullptr>
  inline const auto& val(size_t /* i */) const noexcept {
    return m_;
  }

  template <typename C = T, require_st_autodiff<C>* = nullptr>
  inline auto val(size_t /* i */) const noexcept {
    return m_.val();
  }

 private:
  static double* place_of_the_numbers(plain_type_t<T>& own,
                                      const Eigen::Index rows,
                                      const Eigen::Index cols) {
    const long n = static_cast<long>(rows * cols);
    if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(n)
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      //// (cut PB1: read only by the density that makes the view, so from the numbers of the
      ////  evaluation, given back with a loop chunk's window, never left to grow with the iterations)
      return ::nico::auto_chunking::numbers_of_the_evaluation(n);
    }
    own.resize(rows, cols);
    return own.data();
  }
  plain_type_t<T> own_;
  Eigen::Map<plain_type_t<T>> m_;
};

template <typename T>
class vector_seq_view<
    T, require_all_t<is_matrix<T>,
                     bool_constant<std::is_reference_v<ref_type_t<T>>
                                   || !std::is_same_v<value_type_t<T>, double>>>> {
#else
template <typename T>
class vector_seq_view<T, require_matrix_t<T>> {
#endif
 public:
#ifdef NICOSTAN_AUTO_CHUNKING
  explicit vector_seq_view(const T& m) : m_(stan::math::to_ref(m)) {}
#else
  explicit vector_seq_view(const T& m) : m_(m) {}
#endif
  static constexpr auto size() { return 1; }
  inline const auto& operator[](size_t /* i */) const noexcept { return m_; }

  template <typename C = T, require_st_arithmetic<C>* = nullptr>
  inline const auto& val(size_t /* i */) const noexcept {
    return m_;
  }

  template <typename C = T, require_st_autodiff<C>* = nullptr>
  inline auto val(size_t /* i */) const noexcept {
    return m_.val();
  }

 private:
  const ref_type_t<T> m_;
};

namespace internal {
template <typename T>
using is_matrix_or_std_vector
    = math::disjunction<is_matrix<T>, is_std_vector<T>>;
}

/**
 * This class provides a low-cost wrapper for situations where you either need
 * an Eigen Vector or RowVector or a std::vector of them and you want to be
 * agnostic between those two options. This is similar to scalar_seq_view but
 * instead of being a sequence-like view over a scalar or seq of scalars, it's
 * a sequence-like view over a Vector or seq of Vectors. Notably this version
 * only allows std::vectors as the outer container type, since we would have
 * difficulty figuring out which contained type was the container otherwise.
 *
 * @tparam S the type inside of the std::vector
 */
template <typename T>
class vector_seq_view<
    T, require_std_vector_vt<internal::is_matrix_or_std_vector, T>> {
 public:
  explicit vector_seq_view(const T& v) noexcept : v_(v) {}
  inline auto size() const noexcept { return v_.size(); }

  inline decltype(auto) operator[](size_t i) const { return v_[i]; }

  template <typename C = T, require_st_arithmetic<C>* = nullptr>
  inline decltype(auto) val(size_t i) const {
    return v_[i];
  }

  template <typename C = T, require_st_autodiff<C>* = nullptr>
  inline auto val(size_t i) const {
    return value_of(v_[i]);
  }

 private:
  const T& v_;
};

}  // namespace stan

#endif
