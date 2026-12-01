#ifndef STAN_IO_DESERIALIZER_HPP
#define STAN_IO_DESERIALIZER_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/nuisance_deserializer_input.hpp>
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
#define NICO_STANS_OWN_BODY ::nico::auto_chunking::inside_stans_own_body nico_stans_own_body;
#else
#define NICO_STANS_OWN_BODY
#endif

#include <stan/math/rev.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_ordered_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sum_to_zero_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/unit_vector_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_row_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_factor_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_corr_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_matrix_constrain_declared.hpp>
namespace nico {
namespace auto_chunking {
struct written_elements_overlay;
template <typename V>
inline written_elements_overlay* acquire_written_overlay(V& x, long& op_k_out);
template <typename U>
inline void written_overlay_set_scalar(written_elements_overlay& ov, long row, const U& val);
inline stan::math::var* vars_on_the_arena(Eigen::Index n);
inline bool bigger_than_min_of_50_and_chunk_size(const long n);
inline stan::math::var_value<double>* vars_kept_for_a_read(const long n);
inline double* numbers_kept_for_a_read(const long n);
template <typename PtrT>
inline PtrT* pointers_kept_for_a_read(const long n);
template <typename Body>
inline void for_each_chunk(const long R, const Body& body);
inline void zero_the_nuisance_gradient_first_written(const double* const first, const long span);
}  // namespace auto_chunking
//// (a bounded matrix's flat lub result held as the matrix over its route's two stores: true when it is so held,
////  false for a small plain result; defined in functions/operands_of_a_function_run_by_chunks.hpp)
namespace chunked_functions {
template <typename Ret, typename V>
inline bool a_bounded_matrix_held_over_its_store(Ret& held,
                                                 const V& x,
                                                 const long rows,
                                                 const long cols);
}  // namespace chunked_functions
}  // namespace nico
#endif

namespace stan {

namespace io {

/**
 * A stream-based reader for integer, scalar, vector, matrix
 * and array data types, with Jacobian calculations.
 *
 * The template parameter <code>T</code> represents the type of
 * scalars and the values in vectors and matrices.  The only
 * requirement on the template type <code>T</code> is that a
 * double can be copied into it, as in
 *
 * <code>T t = 0.0;</code>
 *
 * This includes <code>double</code> itself and the reverse-mode
 * algorithmic differentiation class <code>stan::math::var</code>.
 *
 * <p>For transformed values, the scalar type parameter <code>T</code>
 * must support the transforming operations, such as <code>exp(x)</code>
 * for positive-bounded variables.  It must also support equality and
 * inequality tests with <code>double</code> values.
 *
 * @tparam T Basic scalar type.
 */
template <typename T>
class deserializer {
 private:
  Eigen::Map<const Eigen::Matrix<T, -1, 1>> map_r_;    // map of reals.
  Eigen::Map<const Eigen::Matrix<int, -1, 1>> map_i_;  // map of integers.
  size_t r_size_{0};  // size of reals available.
  size_t i_size_{0};  // size of integers available.
  size_t pos_r_{0};   // current position in map of reals.
  size_t pos_i_{0};   // current position in map of integers.
#ifdef NICOSTAN_AUTO_CHUNKING
  size_t nuisance_size_{0};  // reals of the nuisance block, read before map_r_.
#endif

  /**
   * Return reference to current scalar and increment the internal counter.
   * @param m amount to move `pos_r_` up.
   */
  inline const T& scalar_ptr_increment(size_t m) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (pos_r_ < nuisance_size_) {
      throw std::logic_error("this read of the nuisance block is not one of a vector or a value");
    }
    pos_r_ += m;
    return map_r_.coeffRef(pos_r_ - m - nuisance_size_);
#else
    pos_r_ += m;
    return map_r_.coeffRef(pos_r_ - m);
#endif
  }

  /**
   * Check there are at least m reals left to read
   * @param m Number of reals to read
   * @throws std::runtime_error if there aren't at least m reals left
   */
  void check_r_capacity(size_t m) const {
    STAN_NO_RANGE_CHECKS_RETURN;
    if (pos_r_ + m > r_size_) {
      []() STAN_COLD_PATH {
        throw std::runtime_error("no more scalars to read");
      }();
    }
  }

  /**
   * Check there are at least m integers left to read
   * @param m Number of integers to read
   * @throws std::runtime_error if there aren't at least m integers left
   */
  void check_i_capacity(size_t m) const {
    STAN_NO_RANGE_CHECKS_RETURN;
    if (pos_i_ + m > i_size_) {
      []() STAN_COLD_PATH {
        throw std::runtime_error("no more integers to read");
      }();
    }
  }

  template <typename S, typename K>
  using conditional_var_val_t
      = std::conditional_t<is_var_matrix<S>::value && is_var<T>::value,
                           return_var_matrix_t<K, S, K>, K>;

  template <typename S>
  using is_fp_or_ad = bool_constant<std::is_floating_point<S>::value
                                    || is_autodiff<S>::value>;

 public:
  using matrix_t = Eigen::Matrix<T, -1, -1>;
  using vector_t = Eigen::Matrix<T, -1, 1>;
  using row_vector_t = Eigen::Matrix<T, 1, -1>;

  using map_matrix_t = Eigen::Map<const matrix_t>;
  using map_vector_t = Eigen::Map<const vector_t>;
  using map_row_vector_t = Eigen::Map<const row_vector_t>;

  using var_matrix_t = stan::math::var_value<
      Eigen::Matrix<double, -1, -1>>;
  using var_vector_t
      = stan::math::var_value<Eigen::Matrix<double, -1, 1>>;
  using var_row_vector_t
      = stan::math::var_value<Eigen::Matrix<double, 1, -1>>;

  /**
   * Construct a variable reader using the specified vectors
   * as the source of scalar and integer values for data.  This
   * class holds a reference to the specified data vectors.
   *
   * Attempting to read beyond the end of the data or integer
   * value sequences raises a runtime exception.
   *
   * @param data_r Sequence of scalar values.
   * @param data_i Sequence of integer values.
   */
  template <typename RVec, typename IntVec,
            require_all_vector_like_t<RVec, IntVec>* = nullptr>
  __attribute__((always_inline)) deserializer(const RVec& data_r, const IntVec& data_i)
      : map_r_(data_r.data(), data_r.size()),
        map_i_(data_i.data(), data_i.size()),
        r_size_(data_r.size()),
        i_size_(data_i.size()) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value) {
      //// (the model reads its parameters on the evaluation's tape: auto-chunking's operations start again; NicoStan's
      //// nuisance block, when this read is the one it was given, is read first)
      nico::auto_chunking::start_of_an_evaluation();
      //// (the vars it reads from: the block of the parameters of the evaluation)
      if constexpr (std::is_same<std::decay_t<decltype(*data_r.data())>, stan::math::var_value<double>>::value) {
        nico::auto_chunking::the_parameters_of_the_evaluation(data_r.data(), static_cast<long>(data_r.size()));
      }
      auto* input = nico::chunked_var::current_nuisance_input_of_this_chain_if_any();
      if (input != nullptr && !input->claimed
          && input->main_data == static_cast<const void*>(data_r.data())
          && input->main_size == static_cast<size_t>(data_r.size())
          && (input->main_object == nullptr
              || input->main_object == static_cast<const void*>(&data_r))) {
        input->claimed = true;
        nuisance_size_ = input->nuisance_size;
        r_size_ += nuisance_size_;
      }
    }
#endif
  }

  /**
   * Return the number of scalars remaining to be read.
   *
   * @return Number of scalars left to read.
   */
  inline size_t available() const noexcept { return r_size_ - pos_r_; }

  /**
   * Return the number of integers remaining to be read.
   *
   * @return Number of integers left to read.
   */
  inline size_t available_i() const noexcept { return i_size_ - pos_i_; }

  /**
   * Return the next object in the sequence.
   *
   * @return Next scalar value.
   */
  template <typename Ret, require_t<is_fp_or_ad<Ret>>* = nullptr>
  inline auto read() {
    check_r_capacity(1);
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value) {
      if (pos_r_ < nuisance_size_) {
        return T(nico::auto_chunking::nuisance_value(pos_r_++));
      }
      return T(map_r_.coeffRef(pos_r_++ - nuisance_size_));
    } else {
      return map_r_.coeffRef(pos_r_++);
    }
#else
    return map_r_.coeffRef(pos_r_++);
#endif
  }

  /**
   * Construct a complex variable from the next two reals in the sequence
   *
   * @return Next complex value
   */
  template <typename Ret, require_complex_t<Ret>* = nullptr>
  inline auto read() {
    check_r_capacity(2);
    auto real = scalar_ptr_increment(1);
    auto imag = scalar_ptr_increment(1);
    return std::complex<T>{real, imag};
  }

  /**
   * Return the next integer in the integer sequence.
   *
   * @return Next integer value.
   */
  template <typename Ret, require_integral_t<Ret>* = nullptr>
  inline auto read() {
    check_i_capacity(1);
    return map_i_.coeffRef(pos_i_++);
  }

  /**
   * Return an Eigen column vector of size `m`.
   * @tparam Ret The type to return.
   * @param m Size of column vector.
   */
  template <typename Ret, require_eigen_col_vector_t<Ret>* = nullptr,
            require_not_vt_complex<Ret>* = nullptr>
  inline auto read(Eigen::Index m) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value) {
      //// (the parameters' vars where they are, no copy; a read of the nuisance block where NicoStan keeps it)
      vector_t ret;
      if (unlikely(m == 0)) {
        return ret;
      }
      check_r_capacity(m);
      if (pos_r_ < nuisance_size_) {
        if (pos_r_ + m > nuisance_size_) {
          throw std::logic_error("a read crosses the end of the nuisance block");
        }
        nico::auto_chunking::read_of_the_nuisance_block(ret, pos_r_, m);
        pos_r_ += m;
        return ret;
      }
      nico::auto_chunking::view_of_the_parameters(ret, &scalar_ptr_increment(m), m);
      return ret;
    } else {
      if (unlikely(m == 0)) {
        return map_vector_t(nullptr, m);
      } else {
        check_r_capacity(m);
        return map_vector_t(&scalar_ptr_increment(m), m);
      }
    }
#else
    if (unlikely(m == 0)) {
      return map_vector_t(nullptr, m);
    } else {
      check_r_capacity(m);
      return map_vector_t(&scalar_ptr_increment(m), m);
    }
#endif
  }

  /**
   * Return an Eigen column vector of size `m` with inner complex type.
   * @tparam Ret The type to return.
   * @param m Size of column vector.
   */
  template <typename Ret, require_eigen_col_vector_t<Ret>* = nullptr,
            require_vt_complex<Ret>* = nullptr>
  inline auto read(Eigen::Index m) {
    if (unlikely(m == 0)) {
      return Ret(map_vector_t(nullptr, m));
    } else {
      check_r_capacity(2 * m);
      Ret ret(m);
      for (Eigen::Index i = 0; i < m; ++i) {
        auto real = scalar_ptr_increment(1);
        auto imag = scalar_ptr_increment(1);
        ret.coeffRef(i) = std::complex<T>{real, imag};
      }
      return ret;
    }
  }

  /**
   * Return an Eigen row vector of size `m`.
   * @tparam Ret The type to return.
   * @param m Size of row vector.
   */
  template <typename Ret, require_eigen_row_vector_t<Ret>* = nullptr,
            require_not_vt_complex<Ret>* = nullptr>
  inline auto read(Eigen::Index m) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value) {
      row_vector_t ret;
      if (unlikely(m == 0)) return ret;
      check_r_capacity(m);
      if (pos_r_ < nuisance_size_) {
        if (pos_r_ + m > nuisance_size_) {
          throw std::logic_error("a read crosses the end of the nuisance block");
        }
        nico::auto_chunking::read_of_the_nuisance_block(ret, pos_r_, m);
        pos_r_ += m;
        return ret;
      }
      nico::auto_chunking::view_of_the_parameters(ret, &scalar_ptr_increment(m), m);
      return ret;
    } else {
      if (unlikely(m == 0)) return map_row_vector_t(nullptr, m);
      check_r_capacity(m);
      return map_row_vector_t(&scalar_ptr_increment(m), m);
    }
#else
    if (unlikely(m == 0)) {
      return map_row_vector_t(nullptr, m);
    } else {
      check_r_capacity(m);
      return map_row_vector_t(&scalar_ptr_increment(m), m);
    }
#endif
  }

  /**
   * Return an Eigen row vector of size `m` with inner complex type.
   * @tparam Ret The type to return.
   * @param m Size of row vector.
   */
  template <typename Ret, require_eigen_row_vector_t<Ret>* = nullptr,
            require_vt_complex<Ret>* = nullptr>
  inline auto read(Eigen::Index m) {
    if (unlikely(m == 0)) {
      return Ret(map_row_vector_t(nullptr, m));
    } else {
      check_r_capacity(2 * m);
      Ret ret(m);
      for (Eigen::Index i = 0; i < m; ++i) {
        auto real = scalar_ptr_increment(1);
        auto imag = scalar_ptr_increment(1);
        ret.coeffRef(i) = std::complex<T>{real, imag};
      }
      return ret;
    }
  }

  /**
   * Return an Eigen matrix of size `(rows, cols)`.
   * @tparam Ret The type to return.
   * @param rows The size of the rows of the matrix.
   * @param cols The size of the cols of the matrix.
   */
  template <typename Ret, require_eigen_matrix_dynamic_t<Ret>* = nullptr,
            require_not_vt_complex<Ret>* = nullptr>
  inline auto read(Eigen::Index rows, Eigen::Index cols) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value) {
      matrix_t ret;
      if (rows == 0 || cols == 0) {
        ret.resize(rows, cols);
        return ret;
      }
      const Eigen::Index size = rows * cols;
      check_r_capacity(size);
      if (pos_r_ < nuisance_size_) {
        if (pos_r_ + size > nuisance_size_) {
          throw std::logic_error("a read crosses the end of the nuisance block");
        }
        nico::auto_chunking::read_of_the_nuisance_block(ret, pos_r_, rows, cols);
        pos_r_ += size;
        return ret;
      }
      nico::auto_chunking::read_of_the_parameters(ret, &scalar_ptr_increment(size), rows, cols);
      return ret;
    } else {
      if (rows == 0 || cols == 0) return map_matrix_t(nullptr, rows, cols);
      check_r_capacity(rows * cols);
      return map_matrix_t(&scalar_ptr_increment(rows * cols), rows, cols);
    }
#else
    if (rows == 0 || cols == 0) {
      return map_matrix_t(nullptr, rows, cols);
    } else {
      check_r_capacity(rows * cols);
      return map_matrix_t(&scalar_ptr_increment(rows * cols), rows, cols);
    }
#endif
  }

  /**
   * Return an Eigen matrix of size `(rows, cols)` with complex inner type.
   * @tparam Ret The type to return.
   * @param rows The size of the rows of the matrix.
   * @param cols The size of the cols of the matrix.
   */
  template <typename Ret, require_eigen_matrix_dynamic_t<Ret>* = nullptr,
            require_vt_complex<Ret>* = nullptr>
  inline auto read(Eigen::Index rows, Eigen::Index cols) {
    if (rows == 0 || cols == 0) {
      return Ret(map_matrix_t(nullptr, rows, cols));
    } else {
      check_r_capacity(2 * rows * cols);
      Ret ret(rows, cols);
      for (Eigen::Index i = 0; i < rows * cols; ++i) {
        auto real = scalar_ptr_increment(1);
        auto imag = scalar_ptr_increment(1);
        ret.coeffRef(i) = std::complex<T>{real, imag};
      }
      return ret;
    }
  }

  /**
   * Return a `var_value` with inner Eigen type.
   * @tparam Ret The type to return.
   * @tparam T_ Should never be set by user, set to default value of `T` for
   *  performing deduction on the class's inner type.
   * @tparam Sizes A parameter pack of integral types.
   * @param sizes A parameter pack of integral types representing the
   *  dimensions of the `var_value` matrix or vector.
   */
  template <typename Ret, typename T_ = T, typename... Sizes,
            require_var_t<T_>* = nullptr, require_var_matrix_t<Ret>* = nullptr>
  inline auto read(Sizes... sizes) {
    using stan::math::promote_scalar_t;
    using var_v_t = promote_scalar_t<stan::math::var, value_type_t<Ret>>;
    return stan::math::to_var_value(this->read<var_v_t>(sizes...));
  }

  /**
   * Return an Eigen type when the deserializers inner class is not var.
   * @tparam Ret The type to return.
   * @tparam T_ Should never be set by user, set to default value of `T` for
   *  performing deduction on the class's inner type.
   * @tparam Sizes A parameter pack of integral types.
   * @param sizes A parameter pack of integral types representing the
   *  dimensions of the `var_value` matrix or vector.
   */
  template <typename Ret, typename T_ = T, typename... Sizes,
            require_not_var_t<T_>* = nullptr,
            require_var_matrix_t<Ret>* = nullptr>
  inline auto read(Sizes... sizes) {
    return this->read<value_type_t<Ret>>(sizes...);
  }

  /**
   * Return an `std::vector`
   * @tparam Ret The type to return.
   * @tparam Sizes integral types.
   * @param m The size of the vector.
   * @param dims a possible set of inner container sizes passed to subsequent
   * `read` functions.
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr,
            require_not_same_t<value_type_t<Ret>, T>* = nullptr>
  inline auto read(Eigen::Index m, Sizes... dims) {
    if (unlikely(m == 0)) {
      return std::decay_t<Ret>();
    } else {
#ifdef NICOSTAN_AUTO_CHUNKING
      using elem_t = std::decay_t<value_type_t<Ret>>;
      using row_var_t = Eigen::Matrix<stan::math::var_value<double>, 1, -1>;
      using col_var_t = Eigen::Matrix<stan::math::var_value<double>, -1, 1>;
      using var_vec_t = std::vector<stan::math::var_value<double>>;
      constexpr bool is_fast_elem = std::is_same<elem_t, row_var_t>::value
          || std::is_same<elem_t, col_var_t>::value || std::is_same<elem_t, var_vec_t>::value;
      if constexpr (is_var<T>::value && sizeof...(Sizes) == 1 && is_fast_elem) {
        const Eigen::Index cols = static_cast<Eigen::Index>((dims, ...));
        const size_t total = static_cast<size_t>(m) * static_cast<size_t>(cols);
        if (cols > 0 && this->pos_r_ < nuisance_size_
            && this->pos_r_ + total <= nuisance_size_
            && ::nico::auto_chunking::can_read_nuisance_row_array_fast()) {
          check_r_capacity(total);
          const size_t base_pos = this->pos_r_;
          std::decay_t<Ret> ret_vec(static_cast<size_t>(m));
          if constexpr (std::is_same<elem_t, row_var_t>::value) {
            ::nico::auto_chunking::hold_nuisance_row_array_fast(ret_vec.data(), base_pos, m, cols);
          } else if constexpr (std::is_same<elem_t, col_var_t>::value) {
            ::nico::auto_chunking::hold_nuisance_vec_array_fast(ret_vec.data(), base_pos, m, cols);
          } else {
            ::nico::auto_chunking::hold_nuisance_2d_array_fast(ret_vec, base_pos, m, cols);
          }
          this->pos_r_ += total;
          return ret_vec;
        }
        if (cols > 0 && this->pos_r_ >= nuisance_size_
            && ::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
            && ::nico::auto_chunking::buffer_can_wait(m)) {
          check_r_capacity(total);
          const auto* base_ptr = &scalar_ptr_increment(total);
          std::decay_t<Ret> ret_vec(static_cast<size_t>(m));
          auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cols));
          for (Eigen::Index c = 0; c < cols; c++) {
            col_ops[c] = ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, m, cols);
          }
          if constexpr (std::is_same<elem_t, var_vec_t>::value) {
            ::nico::auto_chunking::hold_column_array_fast(ret_vec, m, cols, col_ops);
          } else {
            ::nico::auto_chunking::hold_column_array_fast(ret_vec.data(), m, cols, col_ops);
          }
          return ret_vec;
        }
      } else if constexpr (is_var<T>::value
                           && std::is_same<elem_t, matrix_t>::value
                           && sizeof...(Sizes) == 2) {
        const Eigen::Index mdims[2] = {static_cast<Eigen::Index>(dims)...};
        const Eigen::Index mr = mdims[0], mc = mdims[1];
        const Eigen::Index elems = mr * mc;
        const size_t total = static_cast<size_t>(m) * static_cast<size_t>(elems);
        if (mr >= 1 && mc >= 1
            && ::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
            && ::nico::auto_chunking::buffer_can_wait(m)) {
          check_r_capacity(total);
          if (this->pos_r_ < nuisance_size_
              && this->pos_r_ + total <= nuisance_size_
              && ::nico::auto_chunking::can_read_nuisance_row_array_fast()) {
            const size_t base_pos = this->pos_r_;
            (void)::nico::auto_chunking::hold_a_strided_nuisance_column(base_pos, m, elems);
            std::decay_t<Ret> ret_vec(static_cast<size_t>(m));
            for (Eigen::Index i = 0; i < m; i++) {
              ::nico::auto_chunking::read_of_the_nuisance_block(
                  ret_vec[static_cast<size_t>(i)],
                  base_pos + static_cast<size_t>(i) * static_cast<size_t>(elems), mr, mc);
            }
            this->pos_r_ += total;
            return ret_vec;
          }
          if (this->pos_r_ >= nuisance_size_) {
            const auto* base_ptr = &scalar_ptr_increment(total);
            (void)::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr, m, elems);
            std::decay_t<Ret> ret_vec(static_cast<size_t>(m));
            for (Eigen::Index i = 0; i < m; i++) {
              ::nico::auto_chunking::read_of_the_parameters(
                  ret_vec[static_cast<size_t>(i)],
                  base_ptr + static_cast<size_t>(i) * static_cast<size_t>(elems), mr, mc);
            }
            return ret_vec;
          }
        }
      } else if constexpr (is_var<T>::value
                           && stan::is_std_vector<elem_t>::value
                           && sizeof...(Sizes) >= 2) {
        const Eigen::Index per_elem = (static_cast<Eigen::Index>(1) * ... * static_cast<Eigen::Index>(dims));
        const size_t total = static_cast<size_t>(m) * static_cast<size_t>(per_elem);
        if (per_elem > 0 && this->pos_r_ + total <= this->r_size_
            && ::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
            && ::nico::auto_chunking::buffer_can_wait(m)) {
          if (this->pos_r_ < nuisance_size_
              && this->pos_r_ + total <= nuisance_size_
              && ::nico::auto_chunking::can_read_nuisance_row_array_fast()) {
            (void)::nico::auto_chunking::hold_a_strided_nuisance_column(this->pos_r_, m, per_elem);
          } else if (this->pos_r_ >= nuisance_size_) {
            const auto* base_ptr = &this->map_r_.coeffRef(this->pos_r_ - nuisance_size_);
            (void)::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr, m, per_elem);
          }
        }
      }
#endif
      std::decay_t<Ret> ret_vec;
      ret_vec.reserve(m);
      for (size_t i = 0; i < m; ++i) {
        ret_vec.emplace_back(this->read<value_type_t<Ret>>(dims...));
      }
      return ret_vec;
    }
  }

  /**
   * Return an `std::vector` of scalars
   * @tparam Ret The type to return.
   * @tparam Sizes integral types.
   * @param m The size of the vector.
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr,
            require_same_t<value_type_t<Ret>, T>* = nullptr>
  inline auto read(Eigen::Index m) {
    if (unlikely(m == 0)) {
      return std::decay_t<Ret>();
    } else {
      check_r_capacity(m);
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (inside the nuisance block one value at a time; after it, the parameters past the block)
      if (this->pos_r_ < nuisance_size_) {
        const size_t nico_position = this->pos_r_;
        if constexpr (is_var<T>::value) {
          if (nico_position + static_cast<size_t>(m) <= nuisance_size_
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
              && ::nico::auto_chunking::buffer_can_wait(m)
              && ::nico::auto_chunking::can_read_nuisance_row_array_fast()) {
            this->pos_r_ += static_cast<size_t>(m);
            return ::nico::auto_chunking::make_a_held_op_array(
                ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(nico_position, m), m);
          }
        }
        std::decay_t<Ret> ret;
        ret.reserve(m);
        for (Eigen::Index i = 0; i < m; i++) {
          ret.emplace_back(read<T>());
        }
        if (nico_position + m <= nuisance_size_) {
          nico::auto_chunking::keep_an_array_read_of_the_nuisance_block(ret.data(), nico_position, m);
        }
        return ret;
      }
      const auto* start_pos = &scalar_ptr_increment(m);
      if constexpr (is_var<T>::value) {
        if (::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
            && ::nico::auto_chunking::buffer_can_wait(m)) {
          return ::nico::auto_chunking::make_a_held_op_array(
              ::nico::auto_chunking::hold_a_read_of_the_parameters(start_pos, m, 1), m);
        }
      }
      return std::decay_t<Ret>(start_pos, start_pos + m);
#else
      const auto* start_pos = &this->map_r_.coeffRef(this->pos_r_);
      const auto* end_pos = &this->map_r_.coeffRef(this->pos_r_ + m);
      this->pos_r_ += m;
      return std::decay_t<Ret>(start_pos, end_pos);
#endif
    }
  }

  /**
   * Return the next object transformed to have the specified
   * lower bound, possibly incrementing the specified reference with the
   * log of the absolute Jacobian determinant of the transform.
   *
   * <p>See <code>stan::math::lb_constrain(T,double,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LB Type of lower bound.
   * @tparam LP Type of log prob.
   * @tparam Sizes A pack of possible sizes to construct the object from.
   * @param lb Lower bound on result.
   * @param lp Reference to log probability variable to increment.
   * @param sizes a pack of sizes to use to construct the return.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  using nico_vst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
  using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
  template <typename B>
  static inline auto nico_constrain_scalar(const B& b) {
    if constexpr (std::is_same<std::decay_t<B>, stan::math::var>::value) return b;
    else return static_cast<double>(b);
  }
  template <typename B>
  struct nico_is_1d_double_vec
      : std::integral_constant<bool,
            std::is_same<std::decay_t<B>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<B>, Eigen::Matrix<double, 1, -1>>::value> {};
  template <typename B>
  struct nico_is_1d_var_vec
      : std::integral_constant<bool,
            std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var, -1, 1>>::value
            || std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var, 1, -1>>::value> {};
  template <typename B>
  struct nico_is_1d_bound
      : std::integral_constant<bool,
            stan::is_stan_scalar<std::decay_t<B>>::value
            || nico_is_1d_double_vec<B>::value
            || nico_is_1d_var_vec<B>::value> {};
  template <typename B>
  static inline auto nico_bound_as_col(const B& b) {
    using DB = std::decay_t<B>;
    if constexpr (stan::is_stan_scalar<DB>::value) {
      return nico_constrain_scalar(b);
    } else if constexpr (std::is_same<DB, Eigen::Matrix<double, 1, -1>>::value) {
      return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(b.data(), b.size());
    } else if constexpr (std::is_same<DB, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
      return stan::math::transpose(b);
    } else {
      return (b);
    }
  }
  template <typename B>
  static inline bool nico_double_bound_has_value(const B& b, const double target) {
    if constexpr (stan::is_stan_scalar<std::decay_t<B>>::value) {
      return static_cast<double>(b) == target;
    } else {
      for (Eigen::Index i = 0; i < b.size(); i++) {
        if (b.coeff(i) == target) return true;
      }
      return false;
    }
  }
  template <typename Ret>
  static inline Ret nico_finish_1d_constrain(const vector_t& col_out) {
    using R = std::decay_t<Ret>;
    if constexpr (std::is_same<R, vector_t>::value) {
      return col_out;
    } else if constexpr (std::is_same<R, row_vector_t>::value) {
      return stan::math::transpose(col_out);
    } else {
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (sweep B: to_array_1d's chunked route (prim/fun/to_array_1d.hpp:26-31, copy_by_chunks, a held array) under
      ////  its own two gates; its own body makes every element (:34-39), so where that route would not take the column it
      ////  stops by name above min(48, chunk_size - 1) elements)
      if constexpr (!is_var<T>::value) {
      } else if constexpr (::nico::chunked_functions::a_rearrangement_takes<std::vector<T>, vector_t>::value) {
        if (!::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(col_out.size()), col_out)) {
          ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_1d of a constrain",
                                                                       static_cast<long>(col_out.size()));
        }
      } else {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_array_1d of a constrain",
                                                                     static_cast<long>(col_out.size()));
      }
#endif
      return stan::math::to_array_1d(col_out);
    }
  }
  inline bool nico_can_chunk_read_span(const size_t total, const Eigen::Index cut_dim) const {
    if (total == 0 || cut_dim <= 0) return false;
    if (!::nico::auto_chunking::more_than_one_chunk()
        || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cut_dim))) {
      return false;
    }
    if (this->pos_r_ < nuisance_size_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
      return this->pos_r_ + total <= nuisance_size_
             && ::nico::auto_chunking::can_read_nuisance_row_array_fast();
#else
      return false;
#endif
    }
    return this->pos_r_ + total <= this->r_size_
           && ::nico::auto_chunking::buffer_can_wait(cut_dim);
  }
  template <typename Ret, typename... Sizes>
  inline bool nico_can_chunk_constrain(Sizes... sizes) const {
    if constexpr (!is_var<T>::value) {
      return false;
    } else {
      using R = std::decay_t<Ret>;
      if constexpr ((std::is_same<R, vector_t>::value
                     || std::is_same<R, row_vector_t>::value
                     || std::is_same<R, std::vector<T>>::value)
                    && sizeof...(Sizes) == 1) {
        const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
        return m > 0 && nico_can_chunk_read_span(static_cast<size_t>(m), m);
      } else if constexpr (std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
        const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
        if (dims[0] <= 0 || dims[1] <= 0) return false;
        const size_t total = static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]);
        if (nico_can_chunk_read_span(total, dims[0])) return true;
        if (dims[1] > dims[0] && nico_can_chunk_read_span(total, dims[1])) {
          return true;
        }
        //// (the decision is on the matrix's total elements, never on one axis: a matrix whose R * C elements are more
        ////  than min(48, chunk_size - 1) though neither R nor C is cut, e.g. 31 x 31, is read as ONE flat span; the
        ////  elementwise constrains run Stan's own column route on it when their bound is a number, and any other bound
        ////  stops by name in nico_apply_chunked_constrain)
        if (nico_can_chunk_read_span(total, static_cast<Eigen::Index>(total))) return true;
        return false;
      } else {
        return false;
      }
    }
  }
  inline vector_t nico_flat_nuisance_read(const size_t base_pos, const Eigen::Index n) {
    vector_t flat;
    reinterpret_cast<nico_vst_t&>(flat).nico_hold(
        ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(base_pos, n), n);
    return flat;
  }
  inline vector_t nico_flat_read(const size_t base_pos, const Eigen::Index n) {
    if (base_pos < nuisance_size_) {
      return nico_flat_nuisance_read(base_pos, n);
    }
    vector_t flat;
    ::nico::auto_chunking::view_of_the_parameters(
        flat, &this->map_r_.coeffRef(base_pos - nuisance_size_), n);
    return flat;
  }
  inline vector_t nico_read_flat_advance(const Eigen::Index n) {
    check_r_capacity(static_cast<size_t>(n));
    const size_t base_pos = this->pos_r_;
    if (base_pos < nuisance_size_) {
      if (base_pos + static_cast<size_t>(n) > nuisance_size_) {
        throw std::logic_error("a read crosses the end of the nuisance block");
      }
      this->pos_r_ += static_cast<size_t>(n);
      return nico_flat_nuisance_read(base_pos, n);
    }
    vector_t flat;
    ::nico::auto_chunking::view_of_the_parameters(
        flat, &scalar_ptr_increment(static_cast<size_t>(n)), n);
    return flat;
  }
  template <typename Mat, typename VecFn>
  inline Mat nico_transform_held_matrix(const Mat& x, VecFn&& fn) {
    namespace ac = ::nico::auto_chunking;
    const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
    const Eigen::Index rows = x.rows(), cols = x.cols();
    Mat out;
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    if (sx.nico_in_columns()) {
      sout.nico_wait(rows, cols);
      for (Eigen::Index j = 0; j < cols; j++) {
        vector_t col_in;
        const std::uintptr_t op_in = sx.nico_operation_of_the_column(j);
        ac::operation_is_shared(op_in);
        reinterpret_cast<nico_vst_t&>(col_in).nico_hold(op_in, rows);
        vector_t col_out = fn(col_in);
        const auto& sout_c = reinterpret_cast<const nico_vst_t&>(col_out);
        if (!sout_c.nico_holds_an_operation()) {
          Mat plain(rows, cols);
          for (Eigen::Index c = 0; c < cols; c++) plain.col(c) = fn(vector_t(x.col(c)));
          return plain;
        }
        const std::uintptr_t op_out = sout_c.nico_operation();
        ac::operation_is_shared(op_out);
        sout.nico_hold_the_column(j, op_out);
      }
      return out;
    }
    if (sx.nico_in_rows()) {
      sout.nico_wait_in_rows(rows, cols);
      for (Eigen::Index i = 0; i < rows; i++) {
        vector_t row_in;
        const std::uintptr_t op_in = sx.nico_operation_of_the_row(i);
        ac::operation_is_shared(op_in);
        reinterpret_cast<nico_vst_t&>(row_in).nico_hold(op_in, cols);
        vector_t row_out = fn(row_in);
        const auto& sout_r = reinterpret_cast<const nico_vst_t&>(row_out);
        if (!sout_r.nico_holds_an_operation()) {
          Mat plain(rows, cols);
          for (Eigen::Index r = 0; r < rows; r++) plain.row(r) = fn(vector_t(x.row(r))).transpose();
          return plain;
        }
        const std::uintptr_t op_out = sout_r.nico_operation();
        ac::operation_is_shared(op_out);
        sout.nico_hold_the_row(i, op_out);
      }
      return out;
    }
    out.resize(rows, cols);
    for (Eigen::Index j = 0; j < cols; j++) out.col(j) = fn(vector_t(x.col(j)));
    return out;
  }
  template <typename VecFn>
  inline matrix_t nico_read_and_transform_matrix(const Eigen::Index rows,
                                                 const Eigen::Index cols,
                                                 VecFn&& fn) {
    if (this->pos_r_ < nuisance_size_) {
      matrix_t x = this->read<matrix_t>(rows, cols);
      return nico_transform_held_matrix(x, std::forward<VecFn>(fn));
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    check_r_capacity(total);
    const T* base_ptr = &scalar_ptr_increment(total);
    matrix_t out;
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    if ((cols > rows || !::nico::auto_chunking::rows_are_cut(static_cast<long>(rows)))
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(cols))) {
      sout.nico_wait_in_rows(rows, cols);
      for (Eigen::Index i = 0; i < rows; i++) {
        vector_t row_in;
        const std::uintptr_t op_in = ::nico::auto_chunking::hold_a_read_of_the_parameters(
            base_ptr + i, cols, rows);
        reinterpret_cast<nico_vst_t&>(row_in).nico_hold(op_in, cols);
        vector_t row_out = fn(row_in);
        const auto& sout_r = reinterpret_cast<const nico_vst_t&>(row_out);
        if (!sout_r.nico_holds_an_operation()) {
          matrix_t plain(rows, cols);
          for (Eigen::Index c = 0; c < cols; c++) {
            vector_t c_in;
            ::nico::auto_chunking::view_of_the_parameters(c_in, base_ptr + c * rows, rows);
            plain.col(c) = fn(c_in);
          }
          return plain;
        }
        const std::uintptr_t op_out = sout_r.nico_operation();
        ::nico::auto_chunking::operation_is_shared(op_out);
        sout.nico_hold_the_row(i, op_out);
      }
      return out;
    }
    sout.nico_wait(rows, cols);
    for (Eigen::Index j = 0; j < cols; j++) {
      vector_t col_in;
      ::nico::auto_chunking::view_of_the_parameters(col_in, base_ptr + j * rows, rows);
      vector_t col_out = fn(col_in);
      const auto& sout_c = reinterpret_cast<const nico_vst_t&>(col_out);
      if (!sout_c.nico_holds_an_operation()) {
        matrix_t plain(rows, cols);
        for (Eigen::Index c = 0; c < cols; c++) {
          vector_t c_in;
          ::nico::auto_chunking::view_of_the_parameters(c_in, base_ptr + c * rows, rows);
          plain.col(c) = fn(c_in);
        }
        return plain;
      }
      const std::uintptr_t op_out = sout_c.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_out);
      sout.nico_hold_the_column(j, op_out);
    }
    return out;
  }
  template <typename ColFn>
  inline matrix_t nico_read_and_transform_matrix_by_col(const Eigen::Index rows,
                                                        const Eigen::Index cols,
                                                        ColFn&& fn) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    const T* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total;
    } else {
      base_ptr = &scalar_ptr_increment(total);
    }
    matrix_t out;
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    sout.nico_wait(rows, cols);
    for (Eigen::Index j = 0; j < cols; j++) {
      vector_t col_in;
      if (from_nuisance) {
        reinterpret_cast<nico_vst_t&>(col_in).nico_hold(
            ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(
                saved_pos + static_cast<size_t>(j) * static_cast<size_t>(rows), rows),
            rows);
      } else {
        ::nico::auto_chunking::view_of_the_parameters(col_in, base_ptr + j * rows, rows);
      }
      vector_t col_out = fn(col_in, j);
      const auto& sout_c = reinterpret_cast<const nico_vst_t&>(col_out);
      if (!sout_c.nico_holds_an_operation()) {
        matrix_t plain(rows, cols);
        for (Eigen::Index c = 0; c < cols; c++) {
          vector_t c_in;
          if (from_nuisance) {
            reinterpret_cast<nico_vst_t&>(c_in).nico_hold(
                ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(
                    saved_pos + static_cast<size_t>(c) * static_cast<size_t>(rows), rows),
                rows);
          } else {
            ::nico::auto_chunking::view_of_the_parameters(c_in, base_ptr + c * rows, rows);
          }
          plain.col(c) = fn(c_in, c);
        }
        return plain;
      }
      const std::uintptr_t op_out = sout_c.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_out);
      sout.nico_hold_the_column(j, op_out);
    }
    return out;
  }
  template <typename Ret, typename VecFn, typename... Sizes>
  inline Ret nico_apply_chunked_constrain(VecFn&& fn, Sizes... sizes) {
    using R = std::decay_t<Ret>;
    if constexpr (std::is_same<R, vector_t>::value) {
      vector_t x = this->read<vector_t>(sizes...);
      return fn(x);
    } else if constexpr (std::is_same<R, row_vector_t>::value) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      vector_t x = nico_read_flat_advance(m);
      return stan::math::transpose(fn(x));
    } else if constexpr (std::is_same<R, std::vector<T>>::value) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      vector_t x = nico_read_flat_advance(m);
      return nico_finish_1d_constrain<R>(fn(x));
    } else {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      //// (a matrix with neither its rows nor its columns cut is here only through nico_can_chunk_constrain's
      ////  total-elements test with a bound that is not a number: no column route takes it, so it stops by name)
      if (!::nico::auto_chunking::rows_are_cut(static_cast<long>(dims[0]))
          && !::nico::auto_chunking::rows_are_cut(static_cast<long>(dims[1]))) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("a constrain of a matrix",
                                                                     static_cast<long>(dims[0] * dims[1]));
      }
      return nico_read_and_transform_matrix(dims[0], dims[1], std::forward<VecFn>(fn));
    }
  }
  template <typename... Sizes>
  static inline Eigen::Index nico_total_elems(Sizes... sizes) {
    Eigen::Index total = 1;
    ((total *= static_cast<Eigen::Index>(sizes)), ...);
    return total;
  }
  template <typename Ret, bool Jacobian, typename LB, typename LP, typename... Sizes>
  inline Ret nico_chunked_constrain_lb(const LB& lb, LP& lp, Sizes... sizes) {
    const auto lb_s = nico_constrain_scalar(lb);
    const double lb_val = stan::math::value_of(lb_s);
    const size_t base_pos = this->pos_r_;
    const Eigen::Index total = nico_total_elems(sizes...);
    if (unlikely(lb_val == stan::math::NEGATIVE_INFTY)) {
      Ret x = this->read<Ret>(sizes...);
      if constexpr (stan::is_constant<LB>::value) return x;
      else return Ret(stan::math::identity_constrain(x, lb));
    }
    //// (a lower bound that is a number, any shape (a vector, row vector, array or matrix): ONE flat read of its values,
    ////  Stan's own lb_constrain of that column chunk by chunk (rev/constraint/lb_constrain.hpp's column route, its
    ////  Jacobian added into lp there, per chunk, once), returned in the shape read; a matrix held over that route's two
    ////  stores, as nico_chunked_constrain_lub holds a matrix. The Jacobian line below is then only for a bound that is
    ////  a stan::math::var)
    if constexpr (std::is_arithmetic<std::decay_t<LB>>::value) {
      const auto flat = nico_read_flat_advance(total);
      const auto flat_x = [&]() {
        if constexpr (Jacobian) {
          return stan::math::lb_constrain(flat, lb_val, lp);
        } else {
          return stan::math::lb_constrain(flat, lb_val);
        }
      }();
      if constexpr (std::is_same<std::decay_t<Ret>, matrix_t>::value) {
        const Eigen::Index rows_of_the_matrix = static_cast<Eigen::Index>(std::get<0>(std::make_tuple(sizes...)));
        const Eigen::Index cols_of_the_matrix = static_cast<Eigen::Index>(std::get<1>(std::make_tuple(sizes...)));
        Ret held;
        if (::nico::chunked_functions::a_bounded_matrix_held_over_its_store(held, flat_x,
                                                                           static_cast<long>(rows_of_the_matrix),
                                                                           static_cast<long>(cols_of_the_matrix))) {
          return held;
        }
        return Ret(Eigen::Map<const Ret>(flat_x.data(), rows_of_the_matrix, cols_of_the_matrix));
      } else {
        return nico_finish_1d_constrain<Ret>(flat_x);
      }
    }
    //// (sweep B: Stan's constrains have chunked routes for bounds that are numbers only, so a bound that is a
    ////  stan::math::var stops by name above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lb_constrain with a bound that is a stan::math::var",
                                                                 static_cast<long>(total));
    if constexpr (Jacobian) lp += stan::math::sum(nico_flat_read(base_pos, total));
    auto fn = [&](const vector_t& c) -> vector_t {
      return stan::math::add(stan::math::exp(c), lb_s);
    };
    return nico_apply_chunked_constrain<Ret>(fn, sizes...);
  }
  template <typename Ret, bool Jacobian, typename UB, typename LP, typename... Sizes>
  inline Ret nico_chunked_constrain_ub(const UB& ub, LP& lp, Sizes... sizes) {
    const auto ub_s = nico_constrain_scalar(ub);
    const double ub_val = stan::math::value_of(ub_s);
    const size_t base_pos = this->pos_r_;
    const Eigen::Index total = nico_total_elems(sizes...);
    if (unlikely(ub_val == stan::math::INFTY)) {
      Ret x = this->read<Ret>(sizes...);
      if constexpr (stan::is_constant<UB>::value) return x;
      else return Ret(stan::math::identity_constrain(x, ub));
    }
    //// (an upper bound that is a number, any shape (a vector, row vector, array or matrix): ONE flat read of its values,
    ////  Stan's own ub_constrain of that column chunk by chunk (rev/constraint/ub_constrain.hpp's column route, its
    ////  Jacobian added into lp there, per chunk, once), returned in the shape read; a matrix held over that route's two
    ////  stores, as nico_chunked_constrain_lub holds a matrix. The Jacobian line below is then only for a bound that is
    ////  a stan::math::var)
    if constexpr (std::is_arithmetic<std::decay_t<UB>>::value) {
      const auto flat = nico_read_flat_advance(total);
      const auto flat_x = [&]() {
        if constexpr (Jacobian) {
          return stan::math::ub_constrain(flat, ub_val, lp);
        } else {
          return stan::math::ub_constrain(flat, ub_val);
        }
      }();
      if constexpr (std::is_same<std::decay_t<Ret>, matrix_t>::value) {
        const Eigen::Index rows_of_the_matrix = static_cast<Eigen::Index>(std::get<0>(std::make_tuple(sizes...)));
        const Eigen::Index cols_of_the_matrix = static_cast<Eigen::Index>(std::get<1>(std::make_tuple(sizes...)));
        Ret held;
        if (::nico::chunked_functions::a_bounded_matrix_held_over_its_store(held, flat_x,
                                                                           static_cast<long>(rows_of_the_matrix),
                                                                           static_cast<long>(cols_of_the_matrix))) {
          return held;
        }
        return Ret(Eigen::Map<const Ret>(flat_x.data(), rows_of_the_matrix, cols_of_the_matrix));
      } else {
        return nico_finish_1d_constrain<Ret>(flat_x);
      }
    }
    //// (sweep B: Stan's constrains have chunked routes for bounds that are numbers only, so a bound that is a
    ////  stan::math::var stops by name above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("ub_constrain with a bound that is a stan::math::var",
                                                                 static_cast<long>(total));
    if constexpr (Jacobian) lp += stan::math::sum(nico_flat_read(base_pos, total));
    auto fn = [&](const vector_t& c) -> vector_t {
      return stan::math::subtract(ub_s, stan::math::exp(c));
    };
    return nico_apply_chunked_constrain<Ret>(fn, sizes...);
  }
  template <typename Ret, bool Jacobian, typename LB, typename UB, typename LP, typename... Sizes>
  inline Ret nico_chunked_constrain_lub(const LB& lb, const UB& ub, LP& lp, Sizes... sizes) {
    const auto lb_s = nico_constrain_scalar(lb);
    const auto ub_s = nico_constrain_scalar(ub);
    const double lb_val = stan::math::value_of(lb_s);
    const double ub_val = stan::math::value_of(ub_s);
    const bool is_lb_inf = lb_val == stan::math::NEGATIVE_INFTY;
    const bool is_ub_inf = ub_val == stan::math::INFTY;
    if (unlikely(is_ub_inf && is_lb_inf)) {
      Ret x = this->read<Ret>(sizes...);
      if constexpr (stan::is_constant<LB>::value && stan::is_constant<UB>::value) return x;
      else return Ret(stan::math::identity_constrain(x, ub, lb));
    }
    if (unlikely(is_ub_inf)) return nico_chunked_constrain_lb<Ret, Jacobian>(lb, lp, sizes...);
    if (unlikely(is_lb_inf)) return nico_chunked_constrain_ub<Ret, Jacobian>(ub, lp, sizes...);
    stan::math::check_less("lub_constrain", "lb", lb_val, ub_val);
    const size_t base_pos = this->pos_r_;
    const Eigen::Index total = nico_total_elems(sizes...);
    const auto diff = ub_s - lb_s;
    //// (bounds that are numbers: each read's Stan lub_constrain, value and Jacobian together, through its chunked
    ////  route (rev/constraint/lub_constrain.hpp, lub_constrain_by_chunks): one pass a chunk for the values, their
    ////  partials and the Jacobian's terms, one node for the reverse, as stock runs it once; nothing replayed)
    //// (a matrix with bounds that are numbers: ONE flat read of its R * C values, ONE Stan lub_constrain of them through
    ////  its chunked route (value, partial and Jacobian once an element, the Jacobian added to lp once), the matrix held
    ////  over that route's two stores, one contiguous column-major R * C, column by column (or row by row) as
    ////  hold_a_matrix_over_two_stores_of_the_evaluation holds a matrix; fn is never called a column at a time, so no
    ////  fallback can add a Jacobian twice. A result that is no such store stops by name; a small result (no route
    ////  ran, at most min(48, chunk_size - 1) values) is the plain matrix of its values)
    if constexpr (std::is_arithmetic<std::decay_t<LB>>::value && std::is_arithmetic<std::decay_t<UB>>::value
                  && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      (void)base_pos;
      (void)diff;
      const Eigen::Index rows_of_the_matrix = static_cast<Eigen::Index>(std::get<0>(std::make_tuple(sizes...)));
      const Eigen::Index cols_of_the_matrix = static_cast<Eigen::Index>(std::get<1>(std::make_tuple(sizes...)));
      const auto flat = nico_read_flat_advance(total);
      const auto flat_x = [&]() {
        if constexpr (Jacobian) {
          return stan::math::lub_constrain(flat, lb_val, ub_val, lp);
        } else {
          return stan::math::lub_constrain(flat, lb_val, ub_val);
        }
      }();
      Ret held;
      if (::nico::chunked_functions::a_bounded_matrix_held_over_its_store(held,
                                                                         flat_x,
                                                                         static_cast<long>(rows_of_the_matrix),
                                                                         static_cast<long>(cols_of_the_matrix))) {
        return held;
      }
      return Ret(Eigen::Map<const Ret>(flat_x.data(), rows_of_the_matrix, cols_of_the_matrix));
    }
    //// (only where nico_apply_chunked_constrain calls fn exactly once, a vector, row vector or array: a matrix held in
    ////  columns may call fn again on every column in its fallback, nico_transform_held_matrix, which would add the
    ////  Jacobian to lp twice; a matrix keeps the path below)
    if constexpr (std::is_arithmetic<std::decay_t<LB>>::value && std::is_arithmetic<std::decay_t<UB>>::value
                  && (std::is_same<std::decay_t<Ret>, vector_t>::value || std::is_same<std::decay_t<Ret>, row_vector_t>::value
                      || std::is_same<std::decay_t<Ret>, std::vector<T>>::value)) {
      (void)base_pos;
      (void)total;
      (void)diff;
      auto fn_of_numbers = [&](const vector_t& c) {
        if constexpr (Jacobian) {
          return stan::math::lub_constrain(c, lb_val, ub_val, lp);
        } else {
          return stan::math::lub_constrain(c, lb_val, ub_val);
        }
      };
      return nico_apply_chunked_constrain<Ret>(fn_of_numbers, sizes...);
    }
    //// (sweep B: Stan's constrains have chunked routes for bounds that are numbers only, so a bound that is a
    ////  stan::math::var stops by name above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain with a bound that is a stan::math::var",
                                                                 static_cast<long>(total));
    //// (bounds that are stan::math::var: each element's Jacobian is log(diff) + neg_abs_x - 2 log1p_exp(neg_abs_x)
    ////  (rev/constraint/lub_constrain.hpp:291). Its x part is Stan's own lub_constrain Jacobian at the number bounds
    ////  0 and 1, where log(1 - 0) is 0, so ONE stan::math::lub_constrain(all_x, 0.0, 1.0, lp) adds it through the
    ////  chunked column route (lub_constrain_by_chunks, :250), per chunk, once, or stops by name (:284); its values
    ////  are not used. The log(diff) part is total * log(diff), one node)
    if constexpr (Jacobian) {
      const vector_t all_x = nico_flat_read(base_pos, total);
      (void)stan::math::lub_constrain(all_x, 0.0, 1.0, lp);
      lp += static_cast<double>(total) * stan::math::log(diff);
    }
    auto fn = [&](const vector_t& c) -> vector_t {
      return stan::math::add(stan::math::multiply(stan::math::inv_logit(c), diff), lb_s);
    };
    return nico_apply_chunked_constrain<Ret>(fn, sizes...);
  }
  template <typename Ret, bool Jacobian, typename Off, typename Mult, typename LP, typename... Sizes>
  inline Ret nico_chunked_constrain_offset_mult(const Off& offset, const Mult& mult, LP& lp, Sizes... sizes) {
    const auto off_s = nico_constrain_scalar(offset);
    const auto mult_s = nico_constrain_scalar(mult);
    stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier", stan::math::value_of(mult_s));
    const Eigen::Index total = nico_total_elems(sizes...);
    //// (an offset and a multiplier that are numbers, any shape (a vector, row vector, array or matrix): ONE flat read of
    ////  its values, Stan's own offset_multiplier_constrain of that column chunk by chunk
    ////  (prim/constraint/offset_multiplier_constrain.hpp's column route, its Jacobian added into lp there, once),
    ////  returned in the shape read; a matrix held over that route's two stores)
    if constexpr (std::is_arithmetic<std::decay_t<Off>>::value && std::is_arithmetic<std::decay_t<Mult>>::value) {
      const double offset_value = static_cast<double>(offset);
      const double multiplier_value = static_cast<double>(mult);
      const auto flat = nico_read_flat_advance(total);
      const auto flat_x = [&]() {
        if constexpr (Jacobian) {
          return stan::math::offset_multiplier_constrain(flat, offset_value, multiplier_value, lp);
        } else {
          return stan::math::offset_multiplier_constrain(flat, offset_value, multiplier_value);
        }
      }();
      if constexpr (std::is_same<std::decay_t<Ret>, matrix_t>::value) {
        const Eigen::Index rows_of_the_matrix = static_cast<Eigen::Index>(std::get<0>(std::make_tuple(sizes...)));
        const Eigen::Index cols_of_the_matrix = static_cast<Eigen::Index>(std::get<1>(std::make_tuple(sizes...)));
        Ret held;
        if (::nico::chunked_functions::a_bounded_matrix_held_over_its_store(held, flat_x,
                                                                           static_cast<long>(rows_of_the_matrix),
                                                                           static_cast<long>(cols_of_the_matrix))) {
          return held;
        }
        return Ret(Eigen::Map<const Ret>(flat_x.data(), rows_of_the_matrix, cols_of_the_matrix));
      } else {
        return nico_finish_1d_constrain<Ret>(flat_x);
      }
    }
    //// (sweep B: Stan's constrains have chunked routes for numbers only, so an offset or a multiplier that is a
    ////  stan::math::var stops by name above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("offset_multiplier_constrain with a stan::math::var",
                                                                 static_cast<long>(total));
    if constexpr (Jacobian) lp += static_cast<double>(total) * stan::math::log(mult_s);
    auto fn = [&](const vector_t& c) -> vector_t {
      return stan::math::add(stan::math::multiply(c, mult_s), off_s);
    };
    return nico_apply_chunked_constrain<Ret>(fn, sizes...);
  }
  template <typename Ret, typename ColFn>
  inline bool nico_try_read_constrain_col_array(
      std::decay_t<Ret>& out_ret,
      ColFn&& col_fn,
      const size_t vecsize,
      const Eigen::Index k_dim) {
    using Elem = std::decay_t<value_type_t<Ret>>;
    if constexpr (!(is_var<T>::value
                    && (std::is_same<Elem, vector_t>::value
                        || std::is_same<Elem, row_vector_t>::value
                        || std::is_same<Elem, std::vector<T>>::value))) {
      return false;
    } else {
      const Eigen::Index n_rows = static_cast<Eigen::Index>(vecsize);
      if (n_rows <= 0 || k_dim < 1) return false;
      const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k_dim);
      const bool col_route_ok = nico_can_chunk_read_span(total, n_rows)
          || (!::nico::auto_chunking::rows_are_cut(static_cast<long>(k_dim))
              && nico_can_chunk_read_span(total, static_cast<Eigen::Index>(total)));
      if (!col_route_ok) return false;
      const size_t saved_pos = this->pos_r_;
      check_r_capacity(total);
      const bool is_nuis = (saved_pos < nuisance_size_);
      const auto* base_ptr = is_nuis ? nullptr : &scalar_ptr_increment(total);
      if (is_nuis) this->pos_r_ += total;
      auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
      bool all_held = true;
      for (Eigen::Index c = 0; c < k_dim; c++) {
        vector_t y_col;
        const std::uintptr_t op_in = is_nuis
            ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                  saved_pos + static_cast<size_t>(c), n_rows, k_dim)
            : ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, n_rows, k_dim);
        reinterpret_cast<nico_vst_t&>(y_col).nico_hold(op_in, n_rows);
        vector_t x_col = col_fn(y_col);
        const auto& st = reinterpret_cast<const nico_vst_t&>(x_col);
        if (!st.nico_holds_an_operation()) {
          all_held = false;
          break;
        }
        col_ops[c] = st.nico_operation();
      }
      if (!all_held) {
        this->pos_r_ = saved_pos;
        return false;
      }
      out_ret.resize(vecsize);
      if constexpr (std::is_same<Elem, std::vector<T>>::value) {
        ::nico::auto_chunking::hold_column_array_fast(out_ret, n_rows, k_dim, col_ops);
      } else {
        ::nico::auto_chunking::hold_column_array_fast(out_ret.data(), n_rows, k_dim, col_ops);
      }
      return true;
    }
  }
  template <typename Ret, bool Jacobian, typename LB, typename LP, typename... InnerSizes>
  inline std::decay_t<Ret> nico_read_constrain_lb_array(
      const LB& lb, LP& lp, const size_t vecsize, InnerSizes... inner_sizes) {
    if constexpr (sizeof...(InnerSizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((inner_sizes, ...));
      const auto lb_s = nico_constrain_scalar(lb);
      const double lb_val = stan::math::value_of(lb_s);
      if (likely(lb_val != stan::math::NEGATIVE_INFTY)) {
        std::decay_t<Ret> fast_ret;
        stan::math::var lp_delta(0.0);
        auto col_fn = [&](const vector_t& c) -> vector_t {
          if constexpr (Jacobian) lp_delta += stan::math::sum(c);
          return stan::math::add(stan::math::exp(c), lb_s);
        };
        if (nico_try_read_constrain_col_array<Ret>(fast_ret, col_fn, vecsize, k_dim)) {
          if constexpr (Jacobian) lp += lp_delta;
          return fast_ret;
        }
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                         && (std::is_arithmetic<std::decay_t<LB>>::value
                             || std::is_same<std::decay_t<LB>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index mr = dims[0], mc = dims[1];
      const double lb_d = stan::math::value_of(lb);
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, mr * mc, lb_d, nico_scalar_bound_vari(lb), 0.0, nullptr,
              [mr, mc](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::lb_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<stan::math::var>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<vector_t>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<row_vector_t>>::value)
                         && (std::is_arithmetic<std::decay_t<LB>>::value || std::is_same<std::decay_t<LB>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index d1 = dims[0], d2 = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_3d_array_bounds<Jacobian, Ret>(
              lp, vecsize, d1, d2, stan::math::value_of(lb), nico_scalar_bound_vari(lb), 0.0, nullptr,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::lb_constrain<Jacobian>(u_col, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && std::is_same<std::decay_t<value_type_t<Ret>>,
                                         std::vector<matrix_t>>::value
                         && (std::is_arithmetic<std::decay_t<LB>>::value || std::is_same<std::decay_t<LB>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      const size_t inner_m = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_nested2d_mat_bounds<Jacobian, Ret>(
              lp, vecsize, inner_m, mr, mc, stan::math::value_of(lb), nico_scalar_bound_vari(lb), 0.0, nullptr,
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::lb_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<std::vector<stan::math::var>>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<vector_t>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<row_vector_t>>>::value)
                         && (std::is_arithmetic<std::decay_t<LB>>::value || std::is_same<std::decay_t<LB>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_4d_array_bounds<Jacobian, Ret>(
              lp, vecsize, dims[0], dims[1], dims[2], stan::math::value_of(lb), nico_scalar_bound_vari(lb), 0.0, nullptr,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::lb_constrain<Jacobian>(u_col, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(InnerSizes) == 1
                    && (std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, row_vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<T>>::value)) {
        const long inner_k = static_cast<long>((inner_sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lb_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(inner_sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; i++) {
      ret.emplace_back(this->read_constrain_lb<value_type_t<Ret>, Jacobian>(lb, lp, inner_sizes...));
    }
    return ret;
  }
  template <typename Ret, bool Jacobian, typename UB, typename LP, typename... InnerSizes>
  inline std::decay_t<Ret> nico_read_constrain_ub_array(
      const UB& ub, LP& lp, const size_t vecsize, InnerSizes... inner_sizes) {
    if constexpr (sizeof...(InnerSizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((inner_sizes, ...));
      const auto ub_s = nico_constrain_scalar(ub);
      const double ub_val = stan::math::value_of(ub_s);
      if (likely(ub_val != stan::math::INFTY)) {
        std::decay_t<Ret> fast_ret;
        stan::math::var lp_delta(0.0);
        auto col_fn = [&](const vector_t& c) -> vector_t {
          if constexpr (Jacobian) lp_delta += stan::math::sum(c);
          return stan::math::subtract(ub_s, stan::math::exp(c));
        };
        if (nico_try_read_constrain_col_array<Ret>(fast_ret, col_fn, vecsize, k_dim)) {
          if constexpr (Jacobian) lp += lp_delta;
          return fast_ret;
        }
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                         && (std::is_arithmetic<std::decay_t<UB>>::value
                             || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index mr = dims[0], mc = dims[1];
      const double ub_d = stan::math::value_of(ub);
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, mr * mc, ub_d, nico_scalar_bound_vari(ub), 0.0, nullptr,
              [mr, mc](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::ub_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<stan::math::var>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<vector_t>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<row_vector_t>>::value)
                         && (std::is_arithmetic<std::decay_t<UB>>::value || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index d1 = dims[0], d2 = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_3d_array_bounds<Jacobian, Ret>(
              lp, vecsize, d1, d2, stan::math::value_of(ub), nico_scalar_bound_vari(ub), 0.0, nullptr,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::ub_constrain<Jacobian>(u_col, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && std::is_same<std::decay_t<value_type_t<Ret>>,
                                         std::vector<matrix_t>>::value
                         && (std::is_arithmetic<std::decay_t<UB>>::value || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      const size_t inner_m = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_nested2d_mat_bounds<Jacobian, Ret>(
              lp, vecsize, inner_m, mr, mc, stan::math::value_of(ub), nico_scalar_bound_vari(ub), 0.0, nullptr,
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::ub_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<std::vector<stan::math::var>>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<vector_t>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<row_vector_t>>>::value)
                         && (std::is_arithmetic<std::decay_t<UB>>::value || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_4d_array_bounds<Jacobian, Ret>(
              lp, vecsize, dims[0], dims[1], dims[2], stan::math::value_of(ub), nico_scalar_bound_vari(ub), 0.0, nullptr,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::ub_constrain<Jacobian>(u_col, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(InnerSizes) == 1
                    && (std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, row_vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<T>>::value)) {
        const long inner_k = static_cast<long>((inner_sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("ub_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(inner_sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; i++) {
      ret.emplace_back(this->read_constrain_ub<value_type_t<Ret>, Jacobian>(ub, lp, inner_sizes...));
    }
    return ret;
  }
  template <typename Ret, bool Jacobian, typename LB, typename UB, typename LP, typename... InnerSizes>
  inline std::decay_t<Ret> nico_read_constrain_lub_array(
      const LB& lb, const UB& ub, LP& lp, const size_t vecsize, InnerSizes... inner_sizes) {
    if constexpr (sizeof...(InnerSizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((inner_sizes, ...));
      const auto lb_s = nico_constrain_scalar(lb);
      const auto ub_s = nico_constrain_scalar(ub);
      const double lb_val = stan::math::value_of(lb_s);
      const double ub_val = stan::math::value_of(ub_s);
      const bool is_lb_inf = (lb_val == stan::math::NEGATIVE_INFTY);
      const bool is_ub_inf = (ub_val == stan::math::INFTY);
      if (likely(!is_lb_inf && !is_ub_inf)) {
        stan::math::check_less("lub_constrain", "lb", lb_val, ub_val);
        const auto diff = ub_s - lb_s;
        std::decay_t<Ret> fast_ret;
        stan::math::var lp_delta(0.0);
        auto col_fn = [&](const vector_t& c) -> vector_t {
          if constexpr (Jacobian) {
            const vector_t neg_abs = stan::math::multiply(-1.0, stan::math::abs(c));
            lp_delta += stan::math::sum(stan::math::subtract(
                neg_abs, stan::math::multiply(2.0, stan::math::log1p_exp(neg_abs))));
          }
          return stan::math::add(stan::math::multiply(stan::math::inv_logit(c), diff), lb_s);
        };
        if (nico_try_read_constrain_col_array<Ret>(fast_ret, col_fn, vecsize, k_dim)) {
          if constexpr (Jacobian) {
            lp += static_cast<double>(static_cast<Eigen::Index>(vecsize) * k_dim)
                      * stan::math::log(diff)
                  + lp_delta;
          }
          return fast_ret;
        }
      } else if (is_ub_inf && !is_lb_inf) {
        return nico_read_constrain_lb_array<Ret, Jacobian>(lb, lp, vecsize, inner_sizes...);
      } else if (is_lb_inf && !is_ub_inf) {
        return nico_read_constrain_ub_array<Ret, Jacobian>(ub, lp, vecsize, inner_sizes...);
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                         && (std::is_arithmetic<std::decay_t<LB>>::value
                             || std::is_same<std::decay_t<LB>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<UB>>::value
                             || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index mr = dims[0], mc = dims[1];
      const double lb_d = stan::math::value_of(lb);
      const double ub_d = stan::math::value_of(ub);
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, mr * mc,
              lb_d, nico_scalar_bound_vari(lb), ub_d, nico_scalar_bound_vari(ub),
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::lub_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<stan::math::var>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<vector_t>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<row_vector_t>>::value)
                         && (std::is_arithmetic<std::decay_t<LB>>::value || std::is_same<std::decay_t<LB>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<UB>>::value || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index d1 = dims[0], d2 = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_3d_array_bounds<Jacobian, Ret>(
              lp, vecsize, d1, d2, stan::math::value_of(lb), nico_scalar_bound_vari(lb), stan::math::value_of(ub), nico_scalar_bound_vari(ub),
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::lub_constrain<Jacobian>(u_col, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && std::is_same<std::decay_t<value_type_t<Ret>>,
                                         std::vector<matrix_t>>::value
                         && (std::is_arithmetic<std::decay_t<LB>>::value || std::is_same<std::decay_t<LB>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<UB>>::value || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      const size_t inner_m = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_nested2d_mat_bounds<Jacobian, Ret>(
              lp, vecsize, inner_m, mr, mc, stan::math::value_of(lb), nico_scalar_bound_vari(lb), stan::math::value_of(ub), nico_scalar_bound_vari(ub),
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::lub_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<std::vector<stan::math::var>>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<vector_t>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<row_vector_t>>>::value)
                         && (std::is_arithmetic<std::decay_t<LB>>::value || std::is_same<std::decay_t<LB>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<UB>>::value || std::is_same<std::decay_t<UB>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_4d_array_bounds<Jacobian, Ret>(
              lp, vecsize, dims[0], dims[1], dims[2], stan::math::value_of(lb), nico_scalar_bound_vari(lb), stan::math::value_of(ub), nico_scalar_bound_vari(ub),
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::lub_constrain<Jacobian>(u_col, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(InnerSizes) == 1
                    && (std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, row_vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<T>>::value)) {
        const long inner_k = static_cast<long>((inner_sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(inner_sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; i++) {
      ret.emplace_back(this->read_constrain_lub<value_type_t<Ret>, Jacobian>(lb, ub, lp, inner_sizes...));
    }
    return ret;
  }
  template <typename Ret, bool Jacobian, typename Offset, typename Mult, typename LP, typename... InnerSizes>
  inline std::decay_t<Ret> nico_read_constrain_offset_mult_array(
      const Offset& offset, const Mult& multiplier, LP& lp, const size_t vecsize, InnerSizes... inner_sizes) {
    if constexpr (sizeof...(InnerSizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((inner_sizes, ...));
      const auto off_s = nico_constrain_scalar(offset);
      const auto mult_s = nico_constrain_scalar(multiplier);
      stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier",
                                        stan::math::value_of(mult_s));
      std::decay_t<Ret> fast_ret;
      auto col_fn = [&](const vector_t& c) -> vector_t {
        return stan::math::add(stan::math::multiply(c, mult_s), off_s);
      };
      if (nico_try_read_constrain_col_array<Ret>(fast_ret, col_fn, vecsize, k_dim)) {
        if constexpr (Jacobian) {
          lp += static_cast<double>(static_cast<Eigen::Index>(vecsize) * k_dim)
                * stan::math::log(mult_s);
        }
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                         && (std::is_arithmetic<std::decay_t<Offset>>::value
                             || std::is_same<std::decay_t<Offset>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<Mult>>::value
                             || std::is_same<std::decay_t<Mult>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index mr = dims[0], mc = dims[1];
      const double off_d = stan::math::value_of(offset);
      const double mult_d = stan::math::value_of(multiplier);
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, mr * mc,
              off_d, nico_scalar_bound_vari(offset), mult_d, nico_scalar_bound_vari(multiplier),
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::offset_multiplier_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 2
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<stan::math::var>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<vector_t>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<row_vector_t>>::value)
                         && (std::is_arithmetic<std::decay_t<Offset>>::value || std::is_same<std::decay_t<Offset>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<Mult>>::value || std::is_same<std::decay_t<Mult>, stan::math::var>::value)) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(inner_sizes)...};
      const Eigen::Index d1 = dims[0], d2 = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_3d_array_bounds<Jacobian, Ret>(
              lp, vecsize, d1, d2, stan::math::value_of(offset), nico_scalar_bound_vari(offset), stan::math::value_of(multiplier), nico_scalar_bound_vari(multiplier),
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::offset_multiplier_constrain<Jacobian>(u_col, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && std::is_same<std::decay_t<value_type_t<Ret>>,
                                         std::vector<matrix_t>>::value
                         && (std::is_arithmetic<std::decay_t<Offset>>::value || std::is_same<std::decay_t<Offset>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<Mult>>::value || std::is_same<std::decay_t<Mult>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      const size_t inner_m = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_nested2d_mat_bounds<Jacobian, Ret>(
              lp, vecsize, inner_m, mr, mc, stan::math::value_of(offset), nico_scalar_bound_vari(offset), stan::math::value_of(multiplier), nico_scalar_bound_vari(multiplier),
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::offset_multiplier_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (sizeof...(InnerSizes) == 3
                         && (std::is_same<std::decay_t<value_type_t<Ret>>,
                                          std::vector<std::vector<std::vector<stan::math::var>>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<vector_t>>>::value
                             || std::is_same<std::decay_t<value_type_t<Ret>>,
                                             std::vector<std::vector<row_vector_t>>>::value)
                         && (std::is_arithmetic<std::decay_t<Offset>>::value || std::is_same<std::decay_t<Offset>, stan::math::var>::value)
                         && (std::is_arithmetic<std::decay_t<Mult>>::value || std::is_same<std::decay_t<Mult>, stan::math::var>::value)) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(inner_sizes)...};
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_4d_array_bounds<Jacobian, Ret>(
              lp, vecsize, dims[0], dims[1], dims[2], stan::math::value_of(offset), nico_scalar_bound_vari(offset), stan::math::value_of(multiplier), nico_scalar_bound_vari(multiplier),
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_col(u.data(), u.size(), 1);
                return stan::math::offset_multiplier_constrain<Jacobian>(u_col, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(InnerSizes) == 1
                    && (std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, row_vector_t>::value
                        || std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<T>>::value)) {
        const long inner_k = static_cast<long>((inner_sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("offset_multiplier_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(inner_sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; i++) {
      ret.emplace_back(this->read_constrain_offset_multiplier<value_type_t<Ret>, Jacobian>(
          offset, multiplier, lp, inner_sizes...));
    }
    return ret;
  }
#endif

  template <typename Ret, bool Jacobian, typename LB, typename LP,
            typename... Sizes>
  inline auto read_constrain_lb(const LB& lb, LP& lp, Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    using R = std::decay_t<Ret>;
    //// (a column with one finite lower bound of numbers, y read by chunks: Stan's own lb_constrain chunk by chunk,
    ////  functions/lb_constrain.hpp)
    if constexpr (is_var<T>::value && std::is_arithmetic<std::decay_t<LB>>::value
                  && std::is_same<R, vector_t>::value && sizeof...(Sizes) == 1) {
      const double lb_value = static_cast<double>(lb);
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      if (m > 0 && lb_value != stan::math::NEGATIVE_INFTY) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(y)) {
          return ::nico::chunked_functions::lb_constrain_by_chunks<Jacobian>(lb_value, y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value && stan::is_stan_scalar<LB>::value) {
      if constexpr (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                    || std::is_same<R, matrix_t>::value || std::is_same<R, std::vector<T>>::value) {
        if (nico_can_chunk_constrain<Ret>(sizes...)) {
          return nico_chunked_constrain_lb<Ret, Jacobian>(lb, lp, sizes...);
        }
      } else if constexpr (stan::is_std_vector<R>::value && sizeof...(Sizes) >= 2) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          return nico_read_constrain_lb_array<Ret, Jacobian>(lb, lp, sizes...);
        }
      }
    } else if constexpr (is_var<T>::value && nico_is_1d_bound<LB>::value
                       && !stan::is_stan_scalar<LB>::value
                       && (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                           || std::is_same<R, std::vector<T>>::value)
                       && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      bool finite_ok = true;
      if constexpr (nico_is_1d_double_vec<LB>::value) {
        finite_ok = !nico_double_bound_has_value(lb, stan::math::NEGATIVE_INFTY);
      }
      if (m > 0 && lb.size() == m && nico_can_chunk_read_span(static_cast<size_t>(m), m)
          && finite_ok) {
        const vector_t x_raw = nico_read_flat_advance(m);
        if constexpr (Jacobian) lp += stan::math::sum(x_raw);
        const vector_t out_col = stan::math::add(stan::math::exp(x_raw), nico_bound_as_col(lb));
        return nico_finish_1d_constrain<Ret>(out_col);
      }
      R mixed_out;
      if (nico_try_read_constrain_1d_mixed_bounds<Jacobian, Ret>(
              lp, m, lb, 0.0, false,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                return stan::math::lb_constrain<Jacobian>(u, p0, lp_loc);
              },
              mixed_out)) {
        return mixed_out;
      }
    } else if constexpr (is_var<T>::value
                       && std::is_same<std::decay_t<LB>, Eigen::Matrix<double, -1, -1>>::value
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      if (rows > 0 && cols >= 1 && lb.rows() == rows && lb.cols() == cols
          && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
          && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows)) {
        bool has_neg_inf = false;
        for (Eigen::Index j = 0; j < cols && !has_neg_inf; j++) {
          for (Eigen::Index i = 0; i < rows; i++) {
            if (lb.coeff(i, j) == stan::math::NEGATIVE_INFTY) { has_neg_inf = true; break; }
          }
        }
        if (!has_neg_inf) {
          const size_t base_pos = this->pos_r_;
          if constexpr (Jacobian) {
            lp += stan::math::sum(nico_flat_read(base_pos, rows * cols));
          }
          return nico_read_and_transform_matrix_by_col(
              rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
                Eigen::Map<const Eigen::Matrix<double, -1, 1>> lb_col(lb.data() + j * rows, rows);
                return stan::math::add(stan::math::exp(c), lb_col);
              });
        }
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, lb, 0.0, false,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                return stan::math::lb_constrain<Jacobian>(u, p0, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && std::is_same<std::decay_t<LB>, matrix_t>::value
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      if (rows > 0 && cols >= 1 && lb.rows() == rows && lb.cols() == cols
          && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
          && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows)) {
        const size_t base_pos = this->pos_r_;
        if constexpr (Jacobian) {
          lp += stan::math::sum(nico_flat_read(base_pos, rows * cols));
        }
        return nico_read_and_transform_matrix_by_col(
            rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
              return stan::math::add(stan::math::exp(c), ::nico::auto_chunking::column_of_a_matrix(lb, j));
            });
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, lb, 0.0, false,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                return stan::math::lb_constrain<Jacobian>(u, p0, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && (nico_is_mat_bound<std::decay_t<LB>>::value
                           || nico_is_mat_arr_bound<std::decay_t<LB>>::value)
                       && std::is_same<R, std::vector<matrix_t>>::value
                       && sizeof...(Sizes) == 3) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_permat_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, lb, 0.0, false,
              [mr, mc](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::lb_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (is_var<T>::value
                       && (nico_is_1d_bound<std::decay_t<LB>>::value
                           || nico_is_vec_arr_bound<std::decay_t<LB>>::value)
                       && nico_is_2d_vec_array_ret<R>::value
                       && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index k_dim = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_vec_array_pervec_bounds<Jacobian, Ret>(
              lp, vecsize, k_dim, lb, 0.0, false,
              [k_dim](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), k_dim, 1);
                return stan::math::lb_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::lb_constrain<Jacobian>(this->read<Ret>(sizes...), lb,
                                              lp);
  }

  /**
   * Return the next object transformed to have the specified
   * upper bound, possibly incrementing the specified reference with the
   * log of the absolute Jacobian determinant of the transform.
   *
   * <p>See <code>stan::math::ub_constrain(T,double,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam UB Type of upper bound.
   * @tparam LP Type of log prob.
   * @param ub Upper bound on result.
   * @param lp Reference to log probability variable to increment.
   * @param sizes a pack of sizes to use to construct the return.
   */
  template <typename Ret, bool Jacobian, typename UB, typename LP,
            typename... Sizes>
  inline auto read_constrain_ub(const UB& ub, LP& lp, Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    using R = std::decay_t<Ret>;
    //// (a column with one finite upper bound of numbers, y read by chunks: Stan's own ub_constrain chunk by chunk,
    ////  functions/ub_constrain.hpp)
    if constexpr (is_var<T>::value && std::is_arithmetic<std::decay_t<UB>>::value
                  && std::is_same<R, vector_t>::value && sizeof...(Sizes) == 1) {
      const double ub_value = static_cast<double>(ub);
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      if (m > 0 && ub_value != stan::math::INFTY) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(y)) {
          return ::nico::chunked_functions::ub_constrain_by_chunks<Jacobian>(ub_value, y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value && stan::is_stan_scalar<UB>::value) {
      if constexpr (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                    || std::is_same<R, matrix_t>::value || std::is_same<R, std::vector<T>>::value) {
        if (nico_can_chunk_constrain<Ret>(sizes...)) {
          return nico_chunked_constrain_ub<Ret, Jacobian>(ub, lp, sizes...);
        }
      } else if constexpr (stan::is_std_vector<R>::value && sizeof...(Sizes) >= 2) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          return nico_read_constrain_ub_array<Ret, Jacobian>(ub, lp, sizes...);
        }
      }
    } else if constexpr (is_var<T>::value && nico_is_1d_bound<UB>::value
                       && !stan::is_stan_scalar<UB>::value
                       && (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                           || std::is_same<R, std::vector<T>>::value)
                       && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      bool finite_ok = true;
      if constexpr (nico_is_1d_double_vec<UB>::value) {
        finite_ok = !nico_double_bound_has_value(ub, stan::math::INFTY);
      }
      if (m > 0 && ub.size() == m && nico_can_chunk_read_span(static_cast<size_t>(m), m)
          && finite_ok) {
        const vector_t x_raw = nico_read_flat_advance(m);
        if constexpr (Jacobian) lp += stan::math::sum(x_raw);
        const vector_t out_col = stan::math::subtract(nico_bound_as_col(ub), stan::math::exp(x_raw));
        return nico_finish_1d_constrain<Ret>(out_col);
      }
      R mixed_out;
      if (nico_try_read_constrain_1d_mixed_bounds<Jacobian, Ret>(
              lp, m, ub, 0.0, false,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                return stan::math::ub_constrain<Jacobian>(u, p0, lp_loc);
              },
              mixed_out)) {
        return mixed_out;
      }
    } else if constexpr (is_var<T>::value
                       && std::is_same<std::decay_t<UB>, Eigen::Matrix<double, -1, -1>>::value
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      if (rows > 0 && cols >= 1 && ub.rows() == rows && ub.cols() == cols
          && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
          && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows)) {
        bool has_pos_inf = false;
        for (Eigen::Index j = 0; j < cols && !has_pos_inf; j++) {
          for (Eigen::Index i = 0; i < rows; i++) {
            if (ub.coeff(i, j) == stan::math::INFTY) { has_pos_inf = true; break; }
          }
        }
        if (!has_pos_inf) {
          const size_t base_pos = this->pos_r_;
          if constexpr (Jacobian) {
            lp += stan::math::sum(nico_flat_read(base_pos, rows * cols));
          }
          return nico_read_and_transform_matrix_by_col(
              rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
                Eigen::Map<const Eigen::Matrix<double, -1, 1>> ub_col(ub.data() + j * rows, rows);
                return stan::math::subtract(ub_col, stan::math::exp(c));
              });
        }
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, ub, 0.0, false,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                return stan::math::ub_constrain<Jacobian>(u, p0, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && std::is_same<std::decay_t<UB>, matrix_t>::value
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      if (rows > 0 && cols >= 1 && ub.rows() == rows && ub.cols() == cols
          && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
          && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows)) {
        const size_t base_pos = this->pos_r_;
        if constexpr (Jacobian) {
          lp += stan::math::sum(nico_flat_read(base_pos, rows * cols));
        }
        return nico_read_and_transform_matrix_by_col(
            rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
              return stan::math::subtract(::nico::auto_chunking::column_of_a_matrix(ub, j), stan::math::exp(c));
            });
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, ub, 0.0, false,
              [](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                return stan::math::ub_constrain<Jacobian>(u, p0, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && (nico_is_mat_bound<std::decay_t<UB>>::value
                           || nico_is_mat_arr_bound<std::decay_t<UB>>::value)
                       && std::is_same<R, std::vector<matrix_t>>::value
                       && sizeof...(Sizes) == 3) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_permat_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, ub, 0.0, false,
              [mr, mc](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::ub_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (is_var<T>::value
                       && (nico_is_1d_bound<std::decay_t<UB>>::value
                           || nico_is_vec_arr_bound<std::decay_t<UB>>::value)
                       && nico_is_2d_vec_array_ret<R>::value
                       && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index k_dim = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_vec_array_pervec_bounds<Jacobian, Ret>(
              lp, vecsize, k_dim, ub, 0.0, false,
              [k_dim](const auto& u, const auto& p0, const auto&, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), k_dim, 1);
                return stan::math::ub_constrain<Jacobian>(u_mat, p0, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::ub_constrain<Jacobian>(this->read<Ret>(sizes...), ub,
                                              lp);
  }

  /**
   * Return the next object transformed to be between the
   * the specified lower and upper bounds.
   *
   * <p>See <code>stan::math::lub_constrain(T, double, double, T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LB Type of lower bound.
   * @tparam UB Type of upper bound.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lb Lower bound.
   * @param ub Upper bound.
   * @param lp Reference to log probability variable to increment.
   * @param sizes Pack of integrals to use to construct the return's type.
   */
  template <typename Ret, bool Jacobian, typename LB, typename UB, typename LP,
            typename... Sizes>
  inline auto read_constrain_lub(const LB& lb, const UB& ub, LP& lp,
                                 Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    using R = std::decay_t<Ret>;
    //// (a matrix of vars with finite bounds that are numbers, a number each or a matrix of numbers of the matrix's size,
    ////  whose R * C elements are more than min(48, chunk_size - 1) though no row or column count is cut, e.g. 31 x 31:
    ////  the decision is on its total elements, never on one axis. ONE flat read of its R * C values, Stan's own
    ////  lub_constrain of that column chunk by chunk (rev/constraint/lub_constrain.hpp's column routes: a number each,
    ////  or one bound pair an element read where the data holds it), the matrix held over that route's two stores as
    ////  nico_chunked_constrain_lub holds a matrix whose rows are cut. Any other shape keeps its named stop.)
    if constexpr (is_var<T>::value && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index rows_of_the_matrix = static_cast<Eigen::Index>(std::get<0>(std::make_tuple(sizes...)));
      const Eigen::Index cols_of_the_matrix = static_cast<Eigen::Index>(std::get<1>(std::make_tuple(sizes...)));
      const Eigen::Index total = rows_of_the_matrix * cols_of_the_matrix;
      if constexpr ((std::is_same<std::decay_t<LB>, Eigen::Matrix<double, -1, -1>>::value
                            || std::is_same<std::decay_t<LB>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                           && (std::is_same<std::decay_t<UB>, Eigen::Matrix<double, -1, -1>>::value
                               || std::is_same<std::decay_t<UB>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
        bool none_infinite = lb.rows() == rows_of_the_matrix && lb.cols() == cols_of_the_matrix
                             && ub.rows() == rows_of_the_matrix && ub.cols() == cols_of_the_matrix;
        for (Eigen::Index i = 0; i < total && none_infinite; i++) {
          none_infinite = lb.coeff(i) != stan::math::NEGATIVE_INFTY && ub.coeff(i) != stan::math::INFTY;
        }
        if (total > 0 && none_infinite && nico_can_chunk_read_span(static_cast<size_t>(total), total)) {
          const auto flat = nico_read_flat_advance(total);
          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> lb_of_every_element(lb.data(), total);
          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> ub_of_every_element(ub.data(), total);
          const auto flat_x = [&]() {
            if constexpr (Jacobian) {
              return stan::math::lub_constrain(flat, lb_of_every_element, ub_of_every_element, lp);
            } else {
              return stan::math::lub_constrain(flat, lb_of_every_element, ub_of_every_element);
            }
          }();
          Ret held;
          if (::nico::chunked_functions::a_bounded_matrix_held_over_its_store(held, flat_x,
                                                                             static_cast<long>(rows_of_the_matrix),
                                                                             static_cast<long>(cols_of_the_matrix))) {
            return held;
          }
          return Ret(Eigen::Map<const Ret>(flat_x.data(), rows_of_the_matrix, cols_of_the_matrix));
        }
      }
    }
    //// (a column with finite lower and upper bounds of numbers, y read by chunks: Stan's own lub_constrain chunk by
    ////  chunk, functions/lub_constrain.hpp)
    if constexpr (is_var<T>::value && std::is_arithmetic<std::decay_t<LB>>::value
                  && std::is_arithmetic<std::decay_t<UB>>::value && std::is_same<R, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const double lb_value = static_cast<double>(lb);
      const double ub_value = static_cast<double>(ub);
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      if (m > 0 && lb_value != stan::math::NEGATIVE_INFTY && ub_value != stan::math::INFTY && lb_value < ub_value) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(y)) {
          return ::nico::chunked_functions::lub_constrain_by_chunks<Jacobian>(lb_value, ub_value, y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value && stan::is_stan_scalar<LB>::value
                  && stan::is_stan_scalar<UB>::value) {
      if constexpr (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                    || std::is_same<R, matrix_t>::value || std::is_same<R, std::vector<T>>::value) {
        if (nico_can_chunk_constrain<Ret>(sizes...)) {
          return nico_chunked_constrain_lub<Ret, Jacobian>(lb, ub, lp, sizes...);
        }
      } else if constexpr (stan::is_std_vector<R>::value && sizeof...(Sizes) >= 2) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          return nico_read_constrain_lub_array<Ret, Jacobian>(lb, ub, lp, sizes...);
        }
      }
    } else if constexpr (is_var<T>::value
                       && stan::is_constant<LB>::value && stan::is_constant<UB>::value
                       && (stan::is_stan_scalar<LB>::value || nico_is_1d_double_vec<LB>::value)
                       && (stan::is_stan_scalar<UB>::value || nico_is_1d_double_vec<UB>::value)
                       && (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                           || std::is_same<R, std::vector<T>>::value)
                       && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      bool dims_ok = (m > 0 && nico_can_chunk_read_span(static_cast<size_t>(m), m));
      if constexpr (nico_is_1d_double_vec<LB>::value) dims_ok = dims_ok && (lb.size() == m);
      if constexpr (nico_is_1d_double_vec<UB>::value) dims_ok = dims_ok && (ub.size() == m);
      if (dims_ok
          && !nico_double_bound_has_value(lb, stan::math::NEGATIVE_INFTY)
          && !nico_double_bound_has_value(ub, stan::math::INFTY)) {
        const auto lb_c = nico_bound_as_col(lb);
        const auto ub_c = nico_bound_as_col(ub);
        bool order_ok = true;
        double sum_log_diff = 0.0;
        for (Eigen::Index i = 0; i < m; i++) {
          double lvi = 0.0;
          double uvi = 0.0;
          if constexpr (stan::is_stan_scalar<LB>::value) lvi = static_cast<double>(lb_c);
          else lvi = lb_c.coeff(i);
          if constexpr (stan::is_stan_scalar<UB>::value) uvi = static_cast<double>(ub_c);
          else uvi = ub_c.coeff(i);
          if (!(lvi < uvi)) { order_ok = false; break; }
          sum_log_diff += std::log(uvi - lvi);
        }
        if (order_ok) {
          const vector_t x_raw = nico_read_flat_advance(m);
          if constexpr (Jacobian) {
            const vector_t neg_abs = stan::math::multiply(-1.0, stan::math::abs(x_raw));
            lp += sum_log_diff
                  + stan::math::sum(stan::math::subtract(
                      neg_abs, stan::math::multiply(2.0, stan::math::log1p_exp(neg_abs))));
          }
          const vector_t u = stan::math::inv_logit(x_raw);
          const vector_t one_minus_u = stan::math::subtract(1.0, u);
          const vector_t part_ub = [&]() -> vector_t {
            if constexpr (stan::is_stan_scalar<UB>::value) return stan::math::multiply(u, ub_c);
            else return stan::math::elt_multiply(u, ub_c);
          }();
          const vector_t part_lb = [&]() -> vector_t {
            if constexpr (stan::is_stan_scalar<LB>::value) return stan::math::multiply(one_minus_u, lb_c);
            else return stan::math::elt_multiply(one_minus_u, lb_c);
          }();
          const vector_t out_col = stan::math::add(part_ub, part_lb);
          return nico_finish_1d_constrain<Ret>(out_col);
        }
      }
      R mixed_out;
      if (nico_try_read_constrain_1d_mixed_bounds<Jacobian, Ret>(
              lp, m, lb, ub, true,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                return stan::math::lub_constrain<Jacobian>(u, p0, p1, lp_loc);
              },
              mixed_out)) {
        return mixed_out;
      }
    } else if constexpr (is_var<T>::value
                       && nico_is_1d_bound<LB>::value && nico_is_1d_bound<UB>::value
                       && !(stan::is_stan_scalar<LB>::value && stan::is_stan_scalar<UB>::value)
                       && (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                           || std::is_same<R, std::vector<T>>::value)
                       && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      bool dims_ok = (m > 0 && nico_can_chunk_read_span(static_cast<size_t>(m), m));
      if constexpr (!stan::is_stan_scalar<LB>::value) dims_ok = dims_ok && (lb.size() == m);
      if constexpr (!stan::is_stan_scalar<UB>::value) dims_ok = dims_ok && (ub.size() == m);
      bool finite_ok = true;
      if constexpr (stan::is_constant<LB>::value) {
        finite_ok = finite_ok && !nico_double_bound_has_value(lb, stan::math::NEGATIVE_INFTY);
      }
      if constexpr (stan::is_constant<UB>::value) {
        finite_ok = finite_ok && !nico_double_bound_has_value(ub, stan::math::INFTY);
      }
      if (dims_ok && finite_ok) {
        const auto lb_c = nico_bound_as_col(lb);
        const auto ub_c = nico_bound_as_col(ub);
        const vector_t diff = stan::math::subtract(ub_c, lb_c);
        const vector_t x_raw = nico_read_flat_advance(m);
        if constexpr (Jacobian) {
          const vector_t neg_abs = stan::math::multiply(-1.0, stan::math::abs(x_raw));
          lp += stan::math::sum(stan::math::log(diff))
                + stan::math::sum(stan::math::subtract(
                    neg_abs, stan::math::multiply(2.0, stan::math::log1p_exp(neg_abs))));
        }
        const vector_t u = stan::math::inv_logit(x_raw);
        const vector_t out_col = stan::math::add(lb_c, stan::math::elt_multiply(diff, u));
        return nico_finish_1d_constrain<Ret>(out_col);
      }
      R mixed_out;
      if (nico_try_read_constrain_1d_mixed_bounds<Jacobian, Ret>(
              lp, m, lb, ub, true,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                return stan::math::lub_constrain<Jacobian>(u, p0, p1, lp_loc);
              },
              mixed_out)) {
        return mixed_out;
      }
    } else if constexpr (is_var<T>::value
                       && (stan::is_stan_scalar<LB>::value
                           || std::is_same<std::decay_t<LB>, Eigen::Matrix<double, -1, -1>>::value)
                       && (stan::is_stan_scalar<UB>::value
                           || std::is_same<std::decay_t<UB>, Eigen::Matrix<double, -1, -1>>::value)
                       && !(stan::is_stan_scalar<LB>::value && stan::is_stan_scalar<UB>::value)
                       && stan::is_constant<LB>::value && stan::is_constant<UB>::value
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      bool dims_ok = (rows > 0 && cols >= 1
                      && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
                      && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows));
      if constexpr (!stan::is_stan_scalar<LB>::value) {
        dims_ok = dims_ok && lb.rows() == rows && lb.cols() == cols;
      }
      if constexpr (!stan::is_stan_scalar<UB>::value) {
        dims_ok = dims_ok && ub.rows() == rows && ub.cols() == cols;
      }
      if (dims_ok) {
        bool valid_ok = true;
        double sum_log_diff = 0.0;
        for (Eigen::Index j = 0; j < cols && valid_ok; j++) {
          for (Eigen::Index i = 0; i < rows; i++) {
            double lvi = 0.0;
            double uvi = 0.0;
            if constexpr (stan::is_stan_scalar<LB>::value) lvi = static_cast<double>(lb);
            else lvi = lb.coeff(i, j);
            if constexpr (stan::is_stan_scalar<UB>::value) uvi = static_cast<double>(ub);
            else uvi = ub.coeff(i, j);
            if (lvi == stan::math::NEGATIVE_INFTY || uvi == stan::math::INFTY || !(lvi < uvi)) {
              valid_ok = false;
              break;
            }
            sum_log_diff += std::log(uvi - lvi);
          }
        }
        if (valid_ok) {
          const size_t base_pos = this->pos_r_;
          if constexpr (Jacobian) {
            //// (sweep B: the x part of each element's Jacobian is Stan's own lub_constrain Jacobian at the number bounds
            ////  0 and 1, through its chunked column route, as at nico_chunked_constrain_lub; sum_log_diff is a double)
            const vector_t all_x = nico_flat_read(base_pos, rows * cols);
            (void)stan::math::lub_constrain(all_x, 0.0, 1.0, lp);
            lp += sum_log_diff;
          }
          return nico_read_and_transform_matrix_by_col(
              rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
                const vector_t u = stan::math::inv_logit(c);
                const vector_t one_minus_u = stan::math::subtract(1.0, u);
                const vector_t part_ub = [&]() -> vector_t {
                  if constexpr (stan::is_stan_scalar<UB>::value) {
                    return stan::math::multiply(u, static_cast<double>(ub));
                  } else {
                    Eigen::Map<const Eigen::Matrix<double, -1, 1>> ub_col(ub.data() + j * rows, rows);
                    return stan::math::elt_multiply(u, ub_col);
                  }
                }();
                const vector_t part_lb = [&]() -> vector_t {
                  if constexpr (stan::is_stan_scalar<LB>::value) {
                    return stan::math::multiply(one_minus_u, static_cast<double>(lb));
                  } else {
                    Eigen::Map<const Eigen::Matrix<double, -1, 1>> lb_col(lb.data() + j * rows, rows);
                    return stan::math::elt_multiply(one_minus_u, lb_col);
                  }
                }();
                return stan::math::add(part_ub, part_lb);
              });
        }
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, lb, ub, true,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                return stan::math::lub_constrain<Jacobian>(u, p0, p1, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && (stan::is_stan_scalar<LB>::value
                           || std::is_same<std::decay_t<LB>, Eigen::Matrix<double, -1, -1>>::value
                           || std::is_same<std::decay_t<LB>, matrix_t>::value)
                       && (stan::is_stan_scalar<UB>::value
                           || std::is_same<std::decay_t<UB>, Eigen::Matrix<double, -1, -1>>::value
                           || std::is_same<std::decay_t<UB>, matrix_t>::value)
                       && !(stan::is_stan_scalar<LB>::value && stan::is_stan_scalar<UB>::value)
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      bool dims_ok = (rows > 0 && cols >= 1
                      && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
                      && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows));
      if constexpr (!stan::is_stan_scalar<LB>::value) dims_ok = dims_ok && lb.rows() == rows && lb.cols() == cols;
      if constexpr (!stan::is_stan_scalar<UB>::value) dims_ok = dims_ok && ub.rows() == rows && ub.cols() == cols;
      if (dims_ok) {
        auto get_col = [rows](const auto& b, const Eigen::Index j) {
          using B = std::decay_t<decltype(b)>;
          if constexpr (stan::is_stan_scalar<B>::value) {
            return nico_constrain_scalar(b);
          } else if constexpr (std::is_same<B, Eigen::Matrix<double, -1, -1>>::value) {
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(b.data() + j * rows, rows);
          } else {
            return ::nico::auto_chunking::column_of_a_matrix(b, j);
          }
        };
        const size_t base_pos = this->pos_r_;
        if constexpr (Jacobian) {
          //// (sweep B: the x part of each element's Jacobian is Stan's own lub_constrain Jacobian at the number bounds 0
          ////  and 1, through its chunked column route, as at nico_chunked_constrain_lub)
          const vector_t all_x = nico_flat_read(base_pos, rows * cols);
          (void)stan::math::lub_constrain(all_x, 0.0, 1.0, lp);
          for (Eigen::Index j = 0; j < cols; j++) {
            const vector_t diff_j = stan::math::subtract(get_col(ub, j), get_col(lb, j));
            lp += stan::math::sum(stan::math::log(diff_j));
          }
        }
        return nico_read_and_transform_matrix_by_col(
            rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
              const auto lb_c = get_col(lb, j);
              const auto ub_c = get_col(ub, j);
              const vector_t diff_j = stan::math::subtract(ub_c, lb_c);
              return stan::math::add(lb_c, stan::math::elt_multiply(diff_j, stan::math::inv_logit(c)));
            });
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, lb, ub, true,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                return stan::math::lub_constrain<Jacobian>(u, p0, p1, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && nico_is_any_mat_bound<LB>::value
                       && nico_is_any_mat_bound<UB>::value
                       && !(stan::is_stan_scalar<LB>::value && stan::is_stan_scalar<UB>::value)
                       && std::is_same<R, std::vector<matrix_t>>::value
                       && sizeof...(Sizes) == 3) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_permat_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, lb, ub, true,
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::lub_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (is_var<T>::value
                       && nico_is_any_vec_arr_bound<LB>::value
                       && nico_is_any_vec_arr_bound<UB>::value
                       && !(stan::is_stan_scalar<LB>::value && stan::is_stan_scalar<UB>::value)
                       && nico_is_2d_vec_array_ret<R>::value
                       && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index k_dim = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_vec_array_pervec_bounds<Jacobian, Ret>(
              lp, vecsize, k_dim, lb, ub, true,
              [k_dim](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), k_dim, 1);
                return stan::math::lub_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::lub_constrain<Jacobian>(this->read<Ret>(sizes...), lb,
                                               ub, lp);
  }

  /**
   * Return the next object transformed to have the specified offset and
   * multiplier.
   *
   * <p>See <code>stan::math::offset_multiplier_constrain(T, double,
   * double)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam Offset Type of offset.
   * @tparam Mult Type of multiplier.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param offset Offset.
   * @param multiplier Multiplier.
   * @param lp Reference to log probability variable to increment.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next object transformed to fall between the specified
   * bounds.
   */
  template <typename Ret, bool Jacobian, typename Offset, typename Mult,
            typename LP, typename... Sizes>
  inline auto read_constrain_offset_multiplier(const Offset& offset,
                                               const Mult& multiplier, LP& lp,
                                               Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    using R = std::decay_t<Ret>;
    //// (a column with one offset and one multiplier of numbers, y read by chunks: Stan's own offset_multiplier_constrain
    ////  chunk by chunk, functions/offset_multiplier_constrain.hpp; stock's checks first: offset finite, multiplier
    ////  positive finite)
    if constexpr (is_var<T>::value && std::is_arithmetic<std::decay_t<Offset>>::value
                  && std::is_arithmetic<std::decay_t<Mult>>::value
                  && std::is_same<R, vector_t>::value && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      if (m > 0) {
        const double offset_value = static_cast<double>(offset);
        const double multiplier_value = static_cast<double>(multiplier);
        stan::math::check_finite("offset_multiplier_constrain", "offset", offset_value);
        stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier", multiplier_value);
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(y)) {
          return ::nico::chunked_functions::offset_multiplier_constrain_by_chunks<Jacobian>(
              offset_value, multiplier_value, y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value && stan::is_stan_scalar<Offset>::value
                  && stan::is_stan_scalar<Mult>::value) {
      if constexpr (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                    || std::is_same<R, matrix_t>::value || std::is_same<R, std::vector<T>>::value) {
        if (nico_can_chunk_constrain<Ret>(sizes...)) {
          return nico_chunked_constrain_offset_mult<Ret, Jacobian>(offset, multiplier, lp, sizes...);
        }
      } else if constexpr (stan::is_std_vector<R>::value && sizeof...(Sizes) >= 2) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          return nico_read_constrain_offset_mult_array<Ret, Jacobian>(offset, multiplier, lp, sizes...);
        }
      }
    } else if constexpr (is_var<T>::value
                       && nico_is_1d_bound<Offset>::value && nico_is_1d_bound<Mult>::value
                       && (std::is_same<R, vector_t>::value || std::is_same<R, row_vector_t>::value
                           || std::is_same<R, std::vector<T>>::value)
                       && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      bool dims_ok = (m > 0 && nico_can_chunk_read_span(static_cast<size_t>(m), m));
      if constexpr (!stan::is_stan_scalar<Offset>::value) dims_ok = dims_ok && (offset.size() == m);
      if constexpr (!stan::is_stan_scalar<Mult>::value) dims_ok = dims_ok && (multiplier.size() == m);
      if (dims_ok) {
        const auto off_c = nico_bound_as_col(offset);
        const auto mult_c = nico_bound_as_col(multiplier);
        if constexpr (stan::is_stan_scalar<Mult>::value) {
          stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier",
                                            stan::math::value_of(mult_c));
        } else if constexpr (nico_is_1d_double_vec<Mult>::value) {
          stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier", mult_c);
        }
        const vector_t x_raw = nico_read_flat_advance(m);
        if constexpr (Jacobian) {
          if constexpr (stan::is_stan_scalar<Mult>::value) {
            lp += static_cast<double>(m) * stan::math::log(mult_c);
          } else if constexpr (nico_is_1d_double_vec<Mult>::value) {
            double sum_log_m = 0.0;
            for (Eigen::Index i = 0; i < m; i++) sum_log_m += std::log(mult_c.coeff(i));
            lp += sum_log_m;
          } else {
            lp += stan::math::sum(stan::math::log(mult_c));
          }
        }
        const vector_t scaled = [&]() -> vector_t {
          if constexpr (stan::is_stan_scalar<Mult>::value) {
            return stan::math::multiply(x_raw, mult_c);
          } else {
            return stan::math::elt_multiply(x_raw, mult_c);
          }
        }();
        const vector_t out_col = stan::math::add(scaled, off_c);
        return nico_finish_1d_constrain<Ret>(out_col);
      }
    } else if constexpr (is_var<T>::value
                       && (stan::is_stan_scalar<Offset>::value
                           || std::is_same<std::decay_t<Offset>, Eigen::Matrix<double, -1, -1>>::value)
                       && (stan::is_stan_scalar<Mult>::value
                           || std::is_same<std::decay_t<Mult>, Eigen::Matrix<double, -1, -1>>::value)
                       && !(stan::is_stan_scalar<Offset>::value && stan::is_stan_scalar<Mult>::value)
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      bool dims_ok = (rows > 0 && cols >= 1
                      && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
                      && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows));
      if constexpr (!stan::is_stan_scalar<Offset>::value) {
        dims_ok = dims_ok && offset.rows() == rows && offset.cols() == cols;
      }
      if constexpr (!stan::is_stan_scalar<Mult>::value) {
        dims_ok = dims_ok && multiplier.rows() == rows && multiplier.cols() == cols;
      }
      if (dims_ok) {
        if constexpr (stan::is_stan_scalar<Mult>::value) {
          stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier",
                                            stan::math::value_of(nico_constrain_scalar(multiplier)));
          if constexpr (Jacobian) {
            lp += static_cast<double>(rows * cols) * stan::math::log(nico_constrain_scalar(multiplier));
          }
        } else {
          stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier", multiplier);
          if constexpr (Jacobian) {
            double sum_log_m = 0.0;
            for (Eigen::Index j = 0; j < cols; j++) {
              for (Eigen::Index i = 0; i < rows; i++) sum_log_m += std::log(multiplier.coeff(i, j));
            }
            lp += sum_log_m;
          }
        }
        return nico_read_and_transform_matrix_by_col(
            rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
              const vector_t scaled = [&]() -> vector_t {
                if constexpr (stan::is_stan_scalar<Mult>::value) {
                  return stan::math::multiply(c, nico_constrain_scalar(multiplier));
                } else {
                  Eigen::Map<const Eigen::Matrix<double, -1, 1>> m_col(multiplier.data() + j * rows, rows);
                  return stan::math::elt_multiply(c, m_col);
                }
              }();
              if constexpr (stan::is_stan_scalar<Offset>::value) {
                return stan::math::add(scaled, nico_constrain_scalar(offset));
              } else {
                Eigen::Map<const Eigen::Matrix<double, -1, 1>> o_col(offset.data() + j * rows, rows);
                return stan::math::add(scaled, o_col);
              }
            });
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, offset, multiplier, true,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                return stan::math::offset_multiplier_constrain<Jacobian>(u, p0, p1, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && (stan::is_stan_scalar<Offset>::value
                           || std::is_same<std::decay_t<Offset>, Eigen::Matrix<double, -1, -1>>::value
                           || std::is_same<std::decay_t<Offset>, matrix_t>::value)
                       && (stan::is_stan_scalar<Mult>::value
                           || std::is_same<std::decay_t<Mult>, Eigen::Matrix<double, -1, -1>>::value
                           || std::is_same<std::decay_t<Mult>, matrix_t>::value)
                       && !(stan::is_stan_scalar<Offset>::value && stan::is_stan_scalar<Mult>::value)
                       && std::is_same<R, matrix_t>::value && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const Eigen::Index rows = dims[0], cols = dims[1];
      bool dims_ok = (rows > 0 && cols >= 1
                      && (rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(cols)))
                      && nico_can_chunk_read_span(static_cast<size_t>(rows) * static_cast<size_t>(cols), rows));
      if constexpr (!stan::is_stan_scalar<Offset>::value) dims_ok = dims_ok && offset.rows() == rows && offset.cols() == cols;
      if constexpr (!stan::is_stan_scalar<Mult>::value) dims_ok = dims_ok && multiplier.rows() == rows && multiplier.cols() == cols;
      if (dims_ok) {
        if constexpr (Jacobian) {
          if constexpr (stan::is_stan_scalar<Mult>::value) {
            const auto mult_s = nico_constrain_scalar(multiplier);
            stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier",
                                              stan::math::value_of(mult_s));
            lp += static_cast<double>(rows * cols) * stan::math::log(mult_s);
          } else if constexpr (std::is_same<std::decay_t<Mult>, Eigen::Matrix<double, -1, -1>>::value) {
            stan::math::check_positive_finite("offset_multiplier_constrain", "multiplier", multiplier);
            double sum_log_m = 0.0;
            for (Eigen::Index j = 0; j < cols; j++)
              for (Eigen::Index i = 0; i < rows; i++) sum_log_m += std::log(multiplier.coeff(i, j));
            lp += sum_log_m;
          } else {
            for (Eigen::Index j = 0; j < cols; j++) {
              lp += stan::math::sum(stan::math::log(::nico::auto_chunking::column_of_a_matrix(multiplier, j)));
            }
          }
        }
        return nico_read_and_transform_matrix_by_col(
            rows, cols, [&](const vector_t& c, const Eigen::Index j) -> vector_t {
              const vector_t scaled = [&]() -> vector_t {
                if constexpr (stan::is_stan_scalar<Mult>::value) {
                  return stan::math::multiply(c, nico_constrain_scalar(multiplier));
                } else if constexpr (std::is_same<std::decay_t<Mult>, Eigen::Matrix<double, -1, -1>>::value) {
                  Eigen::Map<const Eigen::Matrix<double, -1, 1>> m_col(multiplier.data() + j * rows, rows);
                  return stan::math::elt_multiply(c, m_col);
                } else {
                  return stan::math::elt_multiply(c, ::nico::auto_chunking::column_of_a_matrix(multiplier, j));
                }
              }();
              if constexpr (stan::is_stan_scalar<Offset>::value) {
                return stan::math::add(scaled, nico_constrain_scalar(offset));
              } else if constexpr (std::is_same<std::decay_t<Offset>, Eigen::Matrix<double, -1, -1>>::value) {
                Eigen::Map<const Eigen::Matrix<double, -1, 1>> o_col(offset.data() + j * rows, rows);
                return stan::math::add(scaled, o_col);
              } else {
                return stan::math::add(scaled, ::nico::auto_chunking::column_of_a_matrix(offset, j));
              }
            });
      }
      matrix_t slice_out;
      if (nico_try_read_constrain_matrix_slices_bounds<Jacobian>(
              lp, rows, cols, offset, multiplier, true,
              [](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                return stan::math::offset_multiplier_constrain<Jacobian>(u, p0, p1, lp_loc);
              },
              slice_out)) {
        return slice_out;
      }
    } else if constexpr (is_var<T>::value
                       && nico_is_any_mat_bound<Offset>::value
                       && nico_is_any_mat_bound<Mult>::value
                       && !(stan::is_stan_scalar<Offset>::value && stan::is_stan_scalar<Mult>::value)
                       && std::is_same<R, std::vector<matrix_t>>::value
                       && sizeof...(Sizes) == 3) {
      const Eigen::Index dims[3] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index mr = dims[1], mc = dims[2];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_matrix_array_permat_bounds<Jacobian, Ret>(
              lp, vecsize, mr, mc, offset, multiplier, true,
              [mr, mc](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), mr, mc);
                return stan::math::offset_multiplier_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    } else if constexpr (is_var<T>::value
                       && nico_is_any_vec_arr_bound<Offset>::value
                       && nico_is_any_vec_arr_bound<Mult>::value
                       && !(stan::is_stan_scalar<Offset>::value && stan::is_stan_scalar<Mult>::value)
                       && nico_is_2d_vec_array_ret<R>::value
                       && sizeof...(Sizes) == 2) {
      const Eigen::Index dims[2] = {static_cast<Eigen::Index>(sizes)...};
      const size_t vecsize = static_cast<size_t>(dims[0]);
      const Eigen::Index k_dim = dims[1];
      std::decay_t<Ret> fast_ret;
      if (nico_try_read_constrain_vec_array_pervec_bounds<Jacobian, Ret>(
              lp, vecsize, k_dim, offset, multiplier, true,
              [k_dim](const auto& u, const auto& p0, const auto& p1, auto& lp_loc) {
                using S = stan::value_type_t<decltype(u)>;
                Eigen::Map<const Eigen::Matrix<S, -1, -1>> u_mat(u.data(), k_dim, 1);
                return stan::math::offset_multiplier_constrain<Jacobian>(u_mat, p0, p1, lp_loc);
              },
              fast_ret)) {
        return fast_ret;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::offset_multiplier_constrain<Jacobian>(
        this->read<Ret>(sizes...), offset, multiplier, lp);
  }

  /**
   * Return the next unit_vector of the specified size (using one fewer
   * unconstrained scalars), incrementing the specified reference with the
   * log absolute Jacobian determinant.
   *
   * <p>See <code>stan::math::unit_vector_constrain(Eigen::Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return The next unit_vector of the specified size.
   * @throw std::invalid_argument if k is zero
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_unit_vector(LP& lp, Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      //// (Stan's unit_vector_constrain run chunk by chunk, functions/unit_vector_constrain.hpp, its lp term
      ////  -0.5 dot_self(y) in its node, when y is read by chunks)
      if (m >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::unit_vector_runs_by_chunks(y)) {
          return ::nico::chunked_functions::unit_vector_constrain_by_chunks<Jacobian>(y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
      if (m > 0 && nico_can_chunk_read_span(static_cast<size_t>(m), m)) {
        vector_t y = this->read<vector_t>(m);
        stan::math::check_nonzero_size("unit_vector_constrain", "y", y);
        const stan::math::var sn = stan::math::sum(stan::math::square(y));
        stan::math::check_positive_finite("unit_vector_constrain", "norm", sn);
        if constexpr (Jacobian) lp -= 0.5 * sn;
        return stan::math::divide(y, stan::math::sqrt(sn));
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::eval(stan::math::unit_vector_constrain<Jacobian>(
        this->read<Ret>(sizes...), lp));
  }

  /**
   * Return the next unit_vector of the specified size (using one fewer
   * unconstrained scalars), incrementing the specified reference with the
   * log absolute Jacobian determinant.
   *
   * <p>See <code>stan::math::unit_vector_constrain(Eigen::Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return The next unit_vector of the specified size.
   * @throw std::invalid_argument if k is zero
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_unit_vector(LP& lp, const size_t vecsize,
                                         Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((sizes, ...));
      const Eigen::Index n_rows = static_cast<Eigen::Index>(vecsize);
      const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k_dim);
      const bool col_route_ok = nico_can_chunk_read_span(total, n_rows)
          || (!::nico::auto_chunking::rows_are_cut(static_cast<long>(k_dim))
              && nico_can_chunk_read_span(total, static_cast<Eigen::Index>(total)));
      if (n_rows > 0 && k_dim >= 2 && col_route_ok) {
        const size_t saved_pos = this->pos_r_;
        check_r_capacity(total);
        const bool is_nuis = (saved_pos < nuisance_size_);
        const auto* base_ptr = is_nuis ? nullptr : &scalar_ptr_increment(total);
        if (is_nuis) this->pos_r_ += total;
        auto* y_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
        vector_t sn;
        for (Eigen::Index c = 0; c < k_dim; c++) {
          const std::uintptr_t op_num = is_nuis
              ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                    saved_pos + static_cast<size_t>(c), n_rows, k_dim)
              : ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, n_rows, k_dim);
          ::nico::auto_chunking::operation_is_shared(op_num);
          y_ops[c] = op_num;
          vector_t y_col;
          reinterpret_cast<nico_vst_t&>(y_col).nico_hold(op_num, n_rows);
          if (c == 0) {
            sn = stan::math::square(y_col);
          } else {
            sn = stan::math::add(sn, stan::math::square(y_col));
          }
        }
        stan::math::check_positive_finite("unit_vector_constrain", "norm", stan::math::min(sn));
        stan::math::check_positive_finite("unit_vector_constrain", "norm", stan::math::max(sn));
        const vector_t norm = stan::math::sqrt(sn);
        auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
        bool all_held = true;
        for (Eigen::Index c = 0; c < k_dim; c++) {
          vector_t y_col;
          reinterpret_cast<nico_vst_t&>(y_col).nico_hold(y_ops[c], n_rows);
          const vector_t x_col = stan::math::elt_divide(y_col, norm);
          const auto& st = reinterpret_cast<const nico_vst_t&>(x_col);
          if (!st.nico_holds_an_operation()) {
            all_held = false;
            break;
          }
          col_ops[c] = st.nico_operation();
        }
        if (all_held) {
          if constexpr (Jacobian) lp -= 0.5 * stan::math::sum(sn);
          std::decay_t<Ret> ret_fast(vecsize);
          ::nico::auto_chunking::hold_column_array_fast(ret_fast.data(), n_rows, k_dim, col_ops);
          return ret_fast;
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<vector_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index k_dim = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index n_free = k_dim;
      if (k_dim >= 2 && n_free > 0) {
        std::decay_t<Ret> ret_fast;
        auto fn = [](const auto& u, auto& lp_loc) {
          return stan::math::unit_vector_constrain<Jacobian>(u, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, k_dim, 1, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(Sizes) == 1 && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value) {
        const long inner_k = static_cast<long>((sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("unit_vector_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_unit_vector<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next simplex of the specified size (using one fewer
   * unconstrained scalars), incrementing the specified reference with the
   * log absolute Jacobian determinant.
   *
   * <p>See <code>stan::math::simplex_constrain(Eigen::Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * @param size Number of cells in simplex to generate.
   * @return The next simplex of the specified size.
   * @throws std::invalid_argument if number of dimensions (`k`) is zero
   */
  template <typename Ret, bool Jacobian, typename LP,
            require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_simplex(LP& lp, size_t size) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, vector_t>::value) {
      stan::math::check_positive("read_simplex", "size", size);
      const Eigen::Index km1 = static_cast<Eigen::Index>(size - 1);
      //// (Stan's simplex_constrain run chunk by chunk, functions/simplex_constrain.hpp, when y is read by chunks)
      if (km1 >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(km1);
        if (::nico::chunked_functions::simplex_runs_by_chunks(y)) {
          return stan::math::simplex_constrain<Jacobian>(y, lp);
        }
        this->pos_r_ = saved_pos;
      }
      if (km1 >= 2 && nico_can_chunk_read_span(static_cast<size_t>(km1), km1)) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(km1);
        const vector_t adj_y = ::nico::auto_chunking::simplex_shift_subtract_of(y);
        const vector_t log_z = stan::math::log_inv_logit(adj_y);
        const vector_t log1m_z = stan::math::log1m_inv_logit(adj_y);
        const vector_t log_stick_before = ::nico::auto_chunking::exclusive_cumulative_sum_of(log1m_z);
        const vector_t x_head = stan::math::exp(stan::math::add(log_z, log_stick_before));
        const stan::math::var x_last = stan::math::exp(stan::math::sum(log1m_z));
        vector_t x = stan::math::append_row(x_head, x_last);
        if (reinterpret_cast<const nico_vst_t&>(x).nico_holds_an_operation()) {
          if constexpr (Jacobian) {
            lp += stan::math::sum(
                stan::math::add(log_stick_before, stan::math::add(log_z, log1m_z)));
          }
          return x;
        }
        this->pos_r_ = saved_pos;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    stan::math::check_positive("read_simplex", "size", size);
    return stan::math::simplex_constrain<Jacobian>(this->read<Ret>(size - 1),
                                                   lp);
  }

  /**
   * Return the next simplex of the specified size (using one fewer
   * unconstrained scalars), incrementing the specified reference with the
   * log absolute Jacobian determinant.
   *
   * <p>See <code>stan::math::simplex_constrain(Eigen::Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return The next simplex of the specified size.
   * @throws std::invalid_argument if number of dimensions (`k`) is zero
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_simplex(LP& lp, const size_t vecsize,
                                     Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((sizes, ...));
      const Eigen::Index n_rows = static_cast<Eigen::Index>(vecsize);
      if (n_rows > 0 && k_dim >= 2) {
        const Eigen::Index km1 = k_dim - 1;
        const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(km1);
        const Eigen::Index out_total = n_rows * k_dim;
        const bool col_route_ok = nico_can_chunk_read_span(total, n_rows)
            || (!::nico::auto_chunking::rows_are_cut(static_cast<long>(km1))
                && nico_can_chunk_read_span(total, out_total));
        if (col_route_ok) {
          const size_t saved_pos = this->pos_r_;
          check_r_capacity(total);
          const bool is_nuis = (saved_pos < nuisance_size_);
          const auto* base_ptr = is_nuis ? nullptr : &scalar_ptr_increment(total);
          if (is_nuis) this->pos_r_ += total;
          vector_t stick_len;
          stan::math::var lp_delta(0.0);
          auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
          bool all_held = true;
          for (Eigen::Index c = 0; c < km1; c++) {
            vector_t y_col;
            const std::uintptr_t op_num = is_nuis
                ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                      saved_pos + static_cast<size_t>(c), n_rows, km1)
                : ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, n_rows, km1);
            reinterpret_cast<nico_vst_t&>(y_col).nico_hold(op_num, n_rows);
            const double shift = std::log(static_cast<double>(km1 - c));
            const vector_t adj_y = stan::math::subtract(y_col, shift);
            const vector_t z = stan::math::inv_logit(adj_y);
            vector_t x_cur;
            if (c == 0) {
              x_cur = z;
              if constexpr (Jacobian) {
                lp_delta += stan::math::sum(
                    stan::math::add(stan::math::log_inv_logit(adj_y),
                                    stan::math::log1m_inv_logit(adj_y)));
              }
              stick_len = stan::math::subtract(1.0, z);
            } else {
              x_cur = stan::math::elt_multiply(stick_len, z);
              if constexpr (Jacobian) {
                lp_delta += stan::math::sum(
                    stan::math::add(stan::math::log(stick_len),
                                    stan::math::add(stan::math::log_inv_logit(adj_y),
                                                    stan::math::log1m_inv_logit(adj_y))));
              }
              stick_len = stan::math::subtract(stick_len, x_cur);
            }
            const auto& st = reinterpret_cast<const nico_vst_t&>(x_cur);
            if (!st.nico_holds_an_operation()) {
              all_held = false;
              break;
            }
            col_ops[c] = st.nico_operation();
          }
          if (all_held) {
            const auto& st_last = reinterpret_cast<const nico_vst_t&>(stick_len);
            if (!st_last.nico_holds_an_operation()) {
              all_held = false;
            } else {
              col_ops[km1] = st_last.nico_operation();
            }
          }
          if (all_held) {
            if constexpr (Jacobian) lp += lp_delta;
            std::decay_t<Ret> ret_fast(vecsize);
            ::nico::auto_chunking::hold_column_array_fast(ret_fast.data(), n_rows, k_dim, col_ops);
            return ret_fast;
          }
          this->pos_r_ = saved_pos;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<vector_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index k_dim = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index n_free = k_dim - 1;
      if (k_dim >= 2 && n_free > 0) {
        std::decay_t<Ret> ret_fast;
        auto fn = [](const auto& u, auto& lp_loc) {
          return stan::math::simplex_constrain<Jacobian>(u, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, k_dim, 1, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(Sizes) == 1 && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value) {
        const long inner_km1 = static_cast<long>((sizes, ...)) - 1;
        inner_chunked = inner_km1 >= 2
                        && !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_km1);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("simplex_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_simplex<value_type_t<Ret>, Jacobian>(lp,
                                                                    sizes...));
    }
    return ret;
  }

  /**
   * Return the next zero sum vector of the specified size (using one fewer
   * unconstrained scalars), incrementing the specified reference with the
   * log absolute Jacobian determinant (no adjustment, in this case).
   *
   * <p>See <code>stan::math::sum_to_zero_constrain(Eigen::Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * @param size Number of cells in zero sum vector to generate.
   * @return The next zero sum of the specified size.
   * @throws std::invalid_argument if number of dimensions (`k`) is zero
   */
  template <typename Ret, bool Jacobian, typename LP,
            require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_sum_to_zero(LP& lp, size_t size) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, vector_t>::value) {
      stan::math::check_positive("read_sum_to_zero", "size", size);
      const Eigen::Index n_free = static_cast<Eigen::Index>(size - 1);
      //// (Stan's sum_to_zero_constrain run chunk by chunk, functions/sum_to_zero_constrain.hpp, when y is read by
      ////  chunks; no Jacobian)
      if (n_free >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(n_free);
        if (::nico::chunked_functions::sum_to_zero_runs_by_chunks(y)) {
          return ::nico::chunked_functions::sum_to_zero_constrain_by_chunks(y);
        }
        this->pos_r_ = saved_pos;
      }
      if (n_free >= 2 && nico_can_chunk_read_span(static_cast<size_t>(n_free), n_free)) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(n_free);
        const vector_t w = ::nico::auto_chunking::sum_to_zero_scale_of(y, false);
        const stan::math::var total_w = stan::math::sum(w);
        const vector_t suffix_w
            = stan::math::subtract(total_w, ::nico::auto_chunking::exclusive_cumulative_sum_of(w));
        const vector_t pos_part = stan::math::append_row(suffix_w, stan::math::var(0.0));
        const vector_t neg_part = stan::math::append_row(
            stan::math::var(0.0), ::nico::auto_chunking::sum_to_zero_scale_of(w, true));
        vector_t z = stan::math::add(pos_part, neg_part);
        if (reinterpret_cast<const nico_vst_t&>(z).nico_holds_an_operation()) {
          return z;
        }
        this->pos_r_ = saved_pos;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    stan::math::check_positive("read_sum_to_zero", "size", size);
    return stan::math::sum_to_zero_constrain<Jacobian>(
        this->read<Ret>(size - 1), lp);
  }

  /**
   * Return the next zero sum vector of the specified size (using one fewer
   * unconstrained scalars), incrementing the specified reference with the
   * log absolute Jacobian determinant (no adjustment, in this case).
   *
   * <p>See <code>stan::math::sum_to_zero_constrain(Eigen::Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return The next zero sum of the specified size.
   * @throws std::invalid_argument if number of dimensions (`k`) is zero
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_sum_to_zero(LP& lp, const size_t vecsize,
                                         Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((sizes, ...));
      const Eigen::Index n_rows = static_cast<Eigen::Index>(vecsize);
      if (n_rows > 0 && k_dim >= 2) {
        const Eigen::Index km1 = k_dim - 1;
        const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(km1);
        const Eigen::Index out_total = n_rows * k_dim;
        const bool col_route_ok = nico_can_chunk_read_span(total, n_rows)
            || (!::nico::auto_chunking::rows_are_cut(static_cast<long>(km1))
                && nico_can_chunk_read_span(total, out_total));
        if (col_route_ok) {
          const size_t saved_pos = this->pos_r_;
          check_r_capacity(total);
          const bool is_nuis = (saved_pos < nuisance_size_);
          const auto* base_ptr = is_nuis ? nullptr : &scalar_ptr_increment(total);
          if (is_nuis) this->pos_r_ += total;
          auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
          bool all_held = true;
          auto make_w_col = [&](const Eigen::Index c) -> vector_t {
            vector_t y_col;
            const std::uintptr_t op_num = is_nuis
                ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                      saved_pos + static_cast<size_t>(c), n_rows, km1)
                : ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, n_rows, km1);
            reinterpret_cast<nico_vst_t&>(y_col).nico_hold(op_num, n_rows);
            const double d = static_cast<double>(c + 1);
            return stan::math::multiply(y_col, 1.0 / std::sqrt(d * (d + 1.0)));
          };
          auto store_col = [&](const Eigen::Index idx, const vector_t& zc) {
            const auto& st = reinterpret_cast<const nico_vst_t&>(zc);
            if (!st.nico_holds_an_operation()) {
              all_held = false;
              return;
            }
            col_ops[idx] = st.nico_operation();
          };
          const vector_t w_last = make_w_col(km1 - 1);
          vector_t sum_w = w_last;
          store_col(km1, stan::math::multiply(w_last, -static_cast<double>(km1)));
          for (Eigen::Index c = km1 - 1; c > 0 && all_held; --c) {
            const vector_t w_prev = make_w_col(c - 1);
            store_col(c, stan::math::subtract(sum_w, stan::math::multiply(w_prev, static_cast<double>(c))));
            sum_w = stan::math::add(sum_w, w_prev);
          }
          if (all_held) store_col(0, sum_w);
          if (all_held) {
            std::decay_t<Ret> ret_fast(vecsize);
            ::nico::auto_chunking::hold_column_array_fast(ret_fast.data(), n_rows, k_dim, col_ops);
            return ret_fast;
          }
          this->pos_r_ = saved_pos;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<vector_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index k_dim = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index n_free = k_dim - 1;
      if (k_dim >= 2 && n_free > 0) {
        std::decay_t<Ret> ret_fast;
        auto fn = [](const auto& u, auto& lp_loc) {
          return stan::math::sum_to_zero_constrain<Jacobian>(u, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, k_dim, 1, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(Sizes) == 1 && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value) {
        const long inner_km1 = static_cast<long>((sizes, ...)) - 1;
        inner_chunked = inner_km1 >= 2
                        && !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_km1);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sum_to_zero_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_sum_to_zero<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next ordered vector of the specified
   * size, incrementing the specified reference with the log
   * absolute Jacobian of the determinant.
   *
   * <p>See <code>stan::math::ordered_constrain(Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next ordered vector of the specified size.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_ordered(LP& lp, Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      //// (Stan's ordered_constrain run chunk by chunk, functions/ordered_constrain.hpp, when y is read by chunks)
      if (m >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::ordered_runs_by_chunks(y)) {
          return ::nico::chunked_functions::ordered_constrain_by_chunks<Jacobian>(y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
      if (m >= 3 && nico_can_chunk_read_span(static_cast<size_t>(m), m - 1)) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        const stan::math::var y0 = ::nico::auto_chunking::element_of_a_held_vector(y, 0);
        const vector_t& y_tail = ::nico::auto_chunking::range_of_a_vector(y, 1, m - 1, 1);
        const vector_t x_tail = stan::math::add(y0, stan::math::cumulative_sum(stan::math::exp(y_tail)));
        vector_t x = stan::math::append_row(y0, x_tail);
        if (reinterpret_cast<const nico_vst_t&>(x).nico_holds_an_operation()) {
          if constexpr (Jacobian) lp += stan::math::sum(y_tail);
          return x;
        }
        this->pos_r_ = saved_pos;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::ordered_constrain<Jacobian>(this->read<Ret>(sizes...),
                                                   lp);
  }

  /**
   * Return the next ordered vector of the specified
   * size, incrementing the specified reference with the log
   * absolute Jacobian of the determinant.
   *
   * <p>See <code>stan::math::ordered_constrain(Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam Sizes A parameter pack of integral types.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next ordered vector of the specified size.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_ordered(LP& lp, const size_t vecsize,
                                     Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((sizes, ...));
      const Eigen::Index n_rows = static_cast<Eigen::Index>(vecsize);
      const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k_dim);
      const bool col_route_ok = nico_can_chunk_read_span(total, n_rows)
          || (!::nico::auto_chunking::rows_are_cut(static_cast<long>(k_dim))
              && nico_can_chunk_read_span(total, static_cast<Eigen::Index>(total)));
      if (n_rows > 0 && k_dim >= 2 && col_route_ok) {
        const size_t saved_pos = this->pos_r_;
        check_r_capacity(total);
        const bool is_nuis = (saved_pos < nuisance_size_);
        const auto* base_ptr = is_nuis ? nullptr : &scalar_ptr_increment(total);
        if (is_nuis) this->pos_r_ += total;
        vector_t x_cur;
        stan::math::var lp_delta(0.0);
        auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
        bool all_held = true;
        for (Eigen::Index c = 0; c < k_dim; c++) {
          vector_t y_col;
          const std::uintptr_t op_num = is_nuis
              ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                    saved_pos + static_cast<size_t>(c), n_rows, k_dim)
              : ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, n_rows, k_dim);
          reinterpret_cast<nico_vst_t&>(y_col).nico_hold(op_num, n_rows);
          if (c == 0) {
            x_cur = y_col;
          } else {
            x_cur = stan::math::add(x_cur, stan::math::exp(y_col));
            if constexpr (Jacobian) lp_delta += stan::math::sum(y_col);
          }
          const auto& st = reinterpret_cast<const nico_vst_t&>(x_cur);
          if (!st.nico_holds_an_operation()) {
            all_held = false;
            break;
          }
          col_ops[c] = st.nico_operation();
        }
        if (all_held) {
          if constexpr (Jacobian) lp += lp_delta;
          std::decay_t<Ret> ret_fast(vecsize);
          ::nico::auto_chunking::hold_column_array_fast(ret_fast.data(), n_rows, k_dim, col_ops);
          return ret_fast;
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<vector_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index k_dim = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index n_free = k_dim;
      if (k_dim >= 2 && n_free > 0) {
        std::decay_t<Ret> ret_fast;
        auto fn = [](const auto& u, auto& lp_loc) {
          return stan::math::ordered_constrain<Jacobian>(u, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, k_dim, 1, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(Sizes) == 1 && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value) {
        const long inner_k = static_cast<long>((sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("ordered_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_ordered<value_type_t<Ret>, Jacobian>(lp,
                                                                    sizes...));
    }
    return ret;
  }

  /**
   * Return the next positive_ordered vector of the specified
   * size, incrementing the specified reference with the log
   * absolute Jacobian of the determinant.
   *
   * <p>See <code>stan::math::positive_ordered_constrain(Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam Sizes A parameter pack of integral types.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next positive_ordered vector of the specified size.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_positive_ordered(LP& lp, Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index m = static_cast<Eigen::Index>((sizes, ...));
      //// (Stan's positive_ordered_constrain run chunk by chunk, functions/positive_ordered_constrain.hpp, its Jacobian,
      ////  prim/constraint's lp += sum(y), in its node, when y is read by chunks)
      if (m >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        if (::nico::chunked_functions::positive_ordered_runs_by_chunks(y)) {
          return ::nico::chunked_functions::positive_ordered_constrain_by_chunks<Jacobian>(y, &lp);
        }
        this->pos_r_ = saved_pos;
      }
      if (m >= 2 && nico_can_chunk_read_span(static_cast<size_t>(m), m)) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(m);
        vector_t x = stan::math::cumulative_sum(stan::math::exp(y));
        if (reinterpret_cast<const nico_vst_t&>(x).nico_holds_an_operation()) {
          if constexpr (Jacobian) lp += stan::math::sum(y);
          return x;
        }
        this->pos_r_ = saved_pos;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::positive_ordered_constrain<Jacobian>(
        this->read<Ret>(sizes...), lp);
  }

  /**
   * Return the next positive_ordered vector of the specified
   * size, incrementing the specified reference with the log
   * absolute Jacobian of the determinant.
   *
   * <p>See <code>stan::math::positive_ordered_constrain(Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam Sizes A parameter pack of integral types.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next positive_ordered vector of the specified size.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_positive_ordered(LP& lp, const size_t vecsize,
                                              Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k_dim = static_cast<Eigen::Index>((sizes, ...));
      const Eigen::Index n_rows = static_cast<Eigen::Index>(vecsize);
      const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k_dim);
      const bool col_route_ok = nico_can_chunk_read_span(total, n_rows)
          || (!::nico::auto_chunking::rows_are_cut(static_cast<long>(k_dim))
              && nico_can_chunk_read_span(total, static_cast<Eigen::Index>(total)));
      if (n_rows > 0 && k_dim >= 2 && col_route_ok) {
        const size_t saved_pos = this->pos_r_;
        check_r_capacity(total);
        const bool is_nuis = (saved_pos < nuisance_size_);
        const auto* base_ptr = is_nuis ? nullptr : &scalar_ptr_increment(total);
        if (is_nuis) this->pos_r_ += total;
        vector_t x_cur;
        stan::math::var lp_delta(0.0);
        auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(k_dim));
        bool all_held = true;
        for (Eigen::Index c = 0; c < k_dim; c++) {
          vector_t y_col;
          const std::uintptr_t op_num = is_nuis
              ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                    saved_pos + static_cast<size_t>(c), n_rows, k_dim)
              : ::nico::auto_chunking::hold_a_read_of_the_parameters(base_ptr + c, n_rows, k_dim);
          reinterpret_cast<nico_vst_t&>(y_col).nico_hold(op_num, n_rows);
          if (c == 0) {
            x_cur = stan::math::exp(y_col);
          } else {
            x_cur = stan::math::add(x_cur, stan::math::exp(y_col));
          }
          if constexpr (Jacobian) lp_delta += stan::math::sum(y_col);
          const auto& st = reinterpret_cast<const nico_vst_t&>(x_cur);
          if (!st.nico_holds_an_operation()) {
            all_held = false;
            break;
          }
          col_ops[c] = st.nico_operation();
        }
        if (all_held) {
          if constexpr (Jacobian) lp += lp_delta;
          std::decay_t<Ret> ret_fast(vecsize);
          ::nico::auto_chunking::hold_column_array_fast(ret_fast.data(), n_rows, k_dim, col_ops);
          return ret_fast;
        }
        this->pos_r_ = saved_pos;
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<vector_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index k_dim = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index n_free = k_dim;
      if (k_dim >= 2 && n_free > 0) {
        std::decay_t<Ret> ret_fast;
        auto fn = [](const auto& u, auto& lp_loc) {
          return stan::math::positive_ordered_constrain<Jacobian>(u, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, k_dim, 1, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      bool inner_chunked = false;
      if constexpr (sizeof...(Sizes) == 1 && std::is_same<std::decay_t<value_type_t<Ret>>, vector_t>::value) {
        const long inner_k = static_cast<long>((sizes, ...));
        inner_chunked = !::nico::auto_chunking::rows_are_cut(static_cast<long>(vecsize))
                        && ::nico::auto_chunking::rows_are_cut(inner_k);
      }
      if (!inner_chunked) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("positive_ordered_constrain of an array",
                                                                     static_cast<long>(vecsize)
                                                                         * static_cast<long>(nico_total_elems(sizes...)));
      }
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_positive_ordered<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next Cholesky factor with the specified
   * dimensionality, reading from an unconstrained vector of the
   * appropriate size, and increment the log probability reference
   * with the log Jacobian adjustment for the transform.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * @param M Rows of Cholesky factor
   * @param N Columns of Cholesky factor
   * @return Next Cholesky factor.
   * @throw std::domain_error if the matrix is not a valid
   *    Cholesky factor.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  template <bool Jacobian, typename LP>
  __attribute__((noinline)) inline bool nico_try_read_cholesky_factor_cov_tall(
      LP& lp, const Eigen::Index M, const Eigen::Index N, matrix_t& out) {
    if (!(M > N && N >= 1)) {
      return false;
    }
    const Eigen::Index rect_rows = M - N;
    const size_t tri_len = static_cast<size_t>((N * (N + 1)) / 2);
    const size_t rect_len = static_cast<size_t>(rect_rows) * static_cast<size_t>(N);
    const size_t total = tri_len + rect_len;
    if (!nico_can_chunk_read_span(total, rect_rows)) return false;
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    const T* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total;
    } else {
      base_ptr = &scalar_ptr_increment(total);
    }
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    sout.nico_wait(M, N);
    stan::math::var lp_delta(0.0);
    const size_t rect_base = saved_pos + tri_len;
    bool ok = true;
    for (Eigen::Index j = 0; j < N; j++) {
      vector_t col_j;
      const std::uintptr_t op_tail = from_nuisance
          ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                rect_base + static_cast<size_t>(j), rect_rows, N)
          : ::nico::auto_chunking::hold_a_read_of_the_parameters(
                base_ptr + tri_len + j, rect_rows, N);
      reinterpret_cast<nico_vst_t&>(col_j).nico_hold(op_tail, rect_rows);
      const size_t diag_off = static_cast<size_t>((j * (j + 1)) / 2 + j);
      const stan::math::var d_raw = from_nuisance
          ? stan::math::var(::nico::auto_chunking::nuisance_value(saved_pos + diag_off))
          : base_ptr[diag_off];
      if constexpr (Jacobian) lp_delta += d_raw;
      const stan::math::var d_exp = stan::math::exp(d_raw);
      std::vector<stan::math::var> blk;
      blk.reserve(25);
      for (Eigen::Index m_end = N; m_end > 0; ) {
        const Eigen::Index m_start = m_end > 25 ? (m_end - 25) : 0;
        if (m_end <= j && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m_end))) {
          col_j = stan::math::append_row(
              stan::math::rep_vector(stan::math::var(0.0), m_end), col_j);
          m_end = 0;
          continue;
        }
        blk.clear();
        for (Eigen::Index m = m_start; m < m_end; m++) {
          if (m < j) {
            blk.emplace_back(0.0);
          } else if (m == j) {
            blk.push_back(d_exp);
          } else {
            const size_t off = static_cast<size_t>((m * (m + 1)) / 2 + j);
            blk.push_back(from_nuisance
                ? stan::math::var(::nico::auto_chunking::nuisance_value(saved_pos + off))
                : base_ptr[off]);
          }
        }
        vector_t bv = stan::math::to_vector(blk);
        col_j = stan::math::append_row(bv, col_j);
        m_end = m_start;
      }
      const auto& sc = reinterpret_cast<const nico_vst_t&>(col_j);
      if (!sc.nico_holds_an_operation()) {
        ok = false;
        break;
      }
      const std::uintptr_t op_col = sc.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_col);
      sout.nico_hold_the_column(j, op_col);
    }
    if (ok) {
      if constexpr (Jacobian) lp += lp_delta;
      return true;
    }
    this->pos_r_ = saved_pos;
    return false;
  }

  template <bool Jacobian, bool IsCovMat, typename LP>
  __attribute__((noinline)) inline bool nico_try_read_cholesky_cov_square(
      LP& lp, const Eigen::Index K, matrix_t& out) {
    if (K < 2) return false;
    const Eigen::Index total = (K * (K + 1)) / 2;
    if (!nico_can_chunk_read_span(static_cast<size_t>(total), total)) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(static_cast<size_t>(total));
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + static_cast<size_t>(total) > nuisance_size_) {
      return false;
    }
    const auto* base_ptr = from_nuisance ? nullptr : &scalar_ptr_increment(static_cast<size_t>(total));
    if (from_nuisance) this->pos_r_ += static_cast<size_t>(total);
    auto read_raw = [&](const Eigen::Index idx) -> stan::math::var {
      return from_nuisance
          ? stan::math::var(::nico::auto_chunking::nuisance_value(saved_pos + static_cast<size_t>(idx)))
          : base_ptr[idx];
    };
    stan::math::var lp_delta(0.0);
    if constexpr (Jacobian && IsCovMat) {
      lp_delta += static_cast<double>(K) * stan::math::LOG_TWO;
    }
    if (::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
      matrix_t L;
      auto& sout = reinterpret_cast<nico_mst_t&>(L);
      sout.nico_wait(K, K);
      for (Eigen::Index j = 0; j < K; j++) {
        vector_t col_v;
        reinterpret_cast<nico_vst_t&>(col_v).nico_wait(K);
        long op_k = -1;
        auto* ov = ::nico::auto_chunking::acquire_written_overlay(col_v, op_k);
        for (Eigen::Index r = 0; r < j; r++) {
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(r), 0.0);
        }
        const Eigen::Index diag_off = (j * (j + 1)) / 2 + j;
        const stan::math::var d_raw = read_raw(diag_off);
        if constexpr (Jacobian) {
          if constexpr (IsCovMat) {
            lp_delta += static_cast<double>(K - j + 1) * d_raw;
          } else {
            lp_delta += d_raw;
          }
        }
        ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(j), stan::math::exp(d_raw));
        for (Eigen::Index m = j + 1; m < K; m++) {
          const Eigen::Index off = (m * (m + 1)) / 2 + j;
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(m), read_raw(off));
        }
        const std::uintptr_t op_c = static_cast<std::uintptr_t>(op_k + 1);
        ::nico::auto_chunking::operation_is_shared(op_c);
        sout.nico_hold_the_column(j, op_c);
      }
      if constexpr (Jacobian) lp += lp_delta;
      if constexpr (IsCovMat) {
        out = stan::math::multiply(L, stan::math::transpose(L));
      } else {
        out = std::move(L);
      }
      return true;
    }
    vector_t y_all;
    if (from_nuisance) {
      y_all = nico_flat_nuisance_read(saved_pos, total);
    } else {
      ::nico::auto_chunking::view_of_the_parameters(y_all, base_ptr, total);
    }
    matrix_t L(K, K);
    L.setZero();
    Eigen::Index pos = 0;
    for (Eigen::Index m = 0; m < K; m++) {
      for (Eigen::Index j = 0; j < m; j++) {
        L.coeffRef(m, j) = ::nico::auto_chunking::element_of_a_held_vector(y_all, pos++);
      }
      const stan::math::var d_raw = ::nico::auto_chunking::element_of_a_held_vector(y_all, pos++);
      if constexpr (Jacobian) {
        if constexpr (IsCovMat) {
          lp_delta += static_cast<double>(K - m + 1) * d_raw;
        } else {
          lp_delta += d_raw;
        }
      }
      L.coeffRef(m, m) = stan::math::exp(d_raw);
    }
    if constexpr (Jacobian) lp += lp_delta;
    if constexpr (IsCovMat) {
      out = stan::math::multiply_lower_tri_self_transpose(L);
    } else {
      out = std::move(L);
    }
    return true;
  }
#endif
  template <typename Ret, bool Jacobian, typename LP,
            require_matrix_t<Ret>* = nullptr>
  inline auto read_constrain_cholesky_factor_cov(LP& lp, Eigen::Index M,
                                                 Eigen::Index N) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      //// (Stan's cholesky_factor_constrain run chunk by chunk, functions/cholesky_factor_constrain.hpp, when its free
      ////  values are read by chunks)
      if (M >= N && N >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>((N * (N + 1)) / 2 + (M - N) * N);
        if (::nico::chunked_functions::cholesky_factor_runs_by_chunks(y, M, N)) {
          matrix_t x_held;
          ::nico::chunked_functions::cholesky_factor_constrain_by_chunks<Jacobian>(y, M, N, &lp, x_held);
          return x_held;
        }
        this->pos_r_ = saved_pos;
      }
      matrix_t out;
      if (M > N && nico_try_read_cholesky_factor_cov_tall<Jacobian>(lp, M, N, out)) {
        return out;
      }
      if (M == N && nico_try_read_cholesky_cov_square<Jacobian, false>(lp, N, out)) {
        return out;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::cholesky_factor_constrain<Jacobian>(
        this->read<conditional_var_val_t<Ret, vector_t>>((N * (N + 1)) / 2
                                                         + (M - N) * N),
        M, N, lp);
  }

  /**
   * Return the next Cholesky factor with the specified
   * dimensionality, reading from an unconstrained vector of the
   * appropriate size, and increment the log probability reference
   * with the log Jacobian adjustment for the transform.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam Sizes A parameter pack of integral types.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next Cholesky factor.
   * @throw std::domain_error if the matrix is not a valid
   *    Cholesky factor.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  template <bool Jacobian, typename Fn>
  struct nico_matrix_array_constrain_vari : public stan::math::vari {
    Fn fn_;
    long n_mats_;
    long n_free_;
    long mat_rows_;
    long mat_cols_;
    bool from_nuisance_;
    size_t saved_pos_;
    const stan::math::var* in_vars_;
    stan::math::vari** in_vis_;
    stan::math::vari** out_vis_;

    nico_matrix_array_constrain_vari(
        double lp_val, Fn fn, long n_mats, long n_free, long mat_rows,
        long mat_cols, bool from_nuisance, size_t saved_pos,
        const stan::math::var* in_vars, stan::math::vari** in_vis,
        stan::math::vari** out_vis)
        : stan::math::vari(lp_val),
          fn_(fn),
          n_mats_(n_mats),
          n_free_(n_free),
          mat_rows_(mat_rows),
          mat_cols_(mat_cols),
          from_nuisance_(from_nuisance),
          saved_pos_(saved_pos),
          in_vars_(in_vars),
          in_vis_(in_vis),
          out_vis_(out_vis) {}

    void chain() final {
      const double lp_seed = Jacobian ? this->adj_ : 0.0;
      const long elems = mat_rows_ * mat_cols_;
      auto run_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
        if (from_nuisance_ && n > 0) {
          auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          if (block != nullptr && block->gradient != nullptr) {
            ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                block->gradient + saved_pos_ + static_cast<size_t>(b) * static_cast<size_t>(n_free_),
                n * n_free_);
          }
        }
#endif
        using var_vec_t = Eigen::Matrix<stan::math::var, -1, 1>;
        for (long i = b; i < b + n; i++) {
          stan::math::vari** const row_vis = out_vis_ + i * elems;
          bool mat_nonzero = (Jacobian && lp_seed != 0.0);
          if (!mat_nonzero) {
            for (long e = 0; e < elems; e++) {
              if (row_vis[e]->adj_ != 0.0) {
                mat_nonzero = true;
                break;
              }
            }
          }
          if (!mat_nonzero) continue;
          stan::math::nested_rev_autodiff nested;
          stan::math::arena_matrix<var_vec_t> u_loc(n_free_);
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos_
                                + static_cast<size_t>(i) * static_cast<size_t>(n_free_);
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p]);
            }
#endif
          } else if (in_vars_ != nullptr) {
            const stan::math::var* src = in_vars_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p].vi_->val_);
            }
          } else {
            stan::math::vari** const src = in_vis_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p]->val_);
            }
          }
          stan::math::var lp_loc(0.0);
          const Eigen::Matrix<stan::math::var, -1, -1> mat_loc = fn_(u_loc, lp_loc);
          if constexpr (Jacobian) {
            if (lp_loc.vi_ != nullptr) lp_loc.vi_->adj_ += lp_seed;
          }
          for (long e = 0; e < elems; e++) {
            const double a = row_vis[e]->adj_;
            if (a != 0.0 && mat_loc.data()[e].vi_ != nullptr) {
              mat_loc.data()[e].vi_->adj_ += a;
            }
          }
          stan::math::grad();
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            double* dst = block->gradient + saved_pos_
                          + static_cast<size_t>(i) * static_cast<size_t>(n_free_);
            for (long p = 0; p < n_free_; p++) dst[p] += u_loc.coeff(p).adj();
#endif
          } else if (in_vars_ != nullptr) {
            const stan::math::var* dst = in_vars_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) dst[p].vi_->adj_ += u_loc.coeff(p).adj();
          } else {
            stan::math::vari** const dst = in_vis_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) dst[p]->adj_ += u_loc.coeff(p).adj();
          }
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats_, run_chunk);
    }
  };

  template <bool Jacobian, typename Fn>
  struct nico_matrix_array_bounds_constrain_vari : public stan::math::vari {
    Fn fn_;
    long n_mats_;
    long n_free_;
    long mat_rows_;
    long mat_cols_;
    bool from_nuisance_;
    size_t saved_pos_;
    const stan::math::var* in_vars_;
    stan::math::vari** in_vis_;
    stan::math::vari** out_vis_;
    double p0_val_;
    stan::math::vari* p0_vi_;
    double p1_val_;
    stan::math::vari* p1_vi_;

    nico_matrix_array_bounds_constrain_vari(
        double lp_val, Fn fn, long n_mats, long n_free, long mat_rows,
        long mat_cols, bool from_nuisance, size_t saved_pos,
        const stan::math::var* in_vars, stan::math::vari** in_vis,
        stan::math::vari** out_vis, double p0_val, stan::math::vari* p0_vi,
        double p1_val, stan::math::vari* p1_vi)
        : stan::math::vari(lp_val),
          fn_(fn),
          n_mats_(n_mats),
          n_free_(n_free),
          mat_rows_(mat_rows),
          mat_cols_(mat_cols),
          from_nuisance_(from_nuisance),
          saved_pos_(saved_pos),
          in_vars_(in_vars),
          in_vis_(in_vis),
          out_vis_(out_vis),
          p0_val_(p0_val),
          p0_vi_(p0_vi),
          p1_val_(p1_val),
          p1_vi_(p1_vi) {}

    void chain() final {
      const double lp_seed = Jacobian ? this->adj_ : 0.0;
      const long elems = mat_rows_ * mat_cols_;
      double p0_adj = 0.0;
      double p1_adj = 0.0;
      auto run_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
        if (from_nuisance_ && n > 0) {
          auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          if (block != nullptr && block->gradient != nullptr) {
            ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                block->gradient + saved_pos_ + static_cast<size_t>(b) * static_cast<size_t>(n_free_),
                n * n_free_);
          }
        }
#endif
        using var_vec_t = Eigen::Matrix<stan::math::var, -1, 1>;
        for (long i = b; i < b + n; i++) {
          stan::math::vari** const row_vis = out_vis_ + i * elems;
          bool mat_nonzero = (Jacobian && lp_seed != 0.0);
          if (!mat_nonzero) {
            for (long e = 0; e < elems; e++) {
              if (row_vis[e]->adj_ != 0.0) {
                mat_nonzero = true;
                break;
              }
            }
          }
          if (!mat_nonzero) continue;
          stan::math::nested_rev_autodiff nested;
          stan::math::arena_matrix<var_vec_t> u_loc(n_free_);
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos_
                                + static_cast<size_t>(i) * static_cast<size_t>(n_free_);
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p]);
            }
#endif
          } else if (in_vars_ != nullptr) {
            const stan::math::var* src = in_vars_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p].vi_->val_);
            }
          } else {
            stan::math::vari** const src = in_vis_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p]->val_);
            }
          }
          stan::math::var p0_loc(p0_val_);
          stan::math::var p1_loc(p1_val_);
          stan::math::var lp_loc(0.0);
          const Eigen::Matrix<stan::math::var, -1, -1> mat_loc
              = fn_(u_loc, p0_loc, p1_loc, lp_loc);
          if constexpr (Jacobian) {
            if (lp_loc.vi_ != nullptr) lp_loc.vi_->adj_ += lp_seed;
          }
          for (long e = 0; e < elems; e++) {
            const double a = row_vis[e]->adj_;
            if (a != 0.0 && mat_loc.data()[e].vi_ != nullptr) {
              mat_loc.data()[e].vi_->adj_ += a;
            }
          }
          stan::math::grad();
          if (p0_vi_ != nullptr) p0_adj += p0_loc.adj();
          if (p1_vi_ != nullptr) p1_adj += p1_loc.adj();
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            double* dst = block->gradient + saved_pos_
                          + static_cast<size_t>(i) * static_cast<size_t>(n_free_);
            for (long p = 0; p < n_free_; p++) dst[p] += u_loc.coeff(p).adj();
#endif
          } else if (in_vars_ != nullptr) {
            const stan::math::var* dst = in_vars_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) dst[p].vi_->adj_ += u_loc.coeff(p).adj();
          } else {
            stan::math::vari** const dst = in_vis_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) dst[p]->adj_ += u_loc.coeff(p).adj();
          }
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats_, run_chunk);
      if (p0_vi_ != nullptr) p0_vi_->adj_ += p0_adj;
      if (p1_vi_ != nullptr) p1_vi_->adj_ += p1_adj;
    }
  };

  template <typename S>
  static inline stan::math::vari* nico_scalar_bound_vari(const S& s) {
    if constexpr (std::is_same<std::decay_t<S>, stan::math::var>::value) {
      return s.vi_;
    } else {
      return nullptr;
    }
  }

  template <typename B>
  struct nico_is_mat_bound
      : std::integral_constant<bool,
          std::is_same<std::decay_t<B>, Eigen::Matrix<double, -1, -1>>::value
          || std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value> {};

  template <typename B>
  struct nico_is_mat_arr_bound
      : std::integral_constant<bool,
          std::is_same<std::decay_t<B>, std::vector<Eigen::Matrix<double, -1, -1>>>::value
          || std::is_same<std::decay_t<B>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>::value> {};

  template <typename B>
  struct nico_is_any_mat_bound
      : std::integral_constant<bool,
          stan::is_stan_scalar<std::decay_t<B>>::value
          || nico_is_mat_bound<std::decay_t<B>>::value
          || nico_is_mat_arr_bound<std::decay_t<B>>::value> {};

  template <typename B>
  struct nico_is_vec_arr_bound
      : std::integral_constant<bool,
          std::is_same<std::decay_t<B>, std::vector<Eigen::Matrix<double, -1, 1>>>::value
          || std::is_same<std::decay_t<B>, std::vector<Eigen::Matrix<double, 1, -1>>>::value
          || std::is_same<std::decay_t<B>, std::vector<std::vector<double>>>::value
          || std::is_same<std::decay_t<B>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
          || std::is_same<std::decay_t<B>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value
          || std::is_same<std::decay_t<B>, std::vector<std::vector<stan::math::var_value<double>>>>::value> {};

  template <typename B>
  struct nico_is_any_vec_arr_bound
      : std::integral_constant<bool,
          stan::is_stan_scalar<std::decay_t<B>>::value
          || nico_is_1d_bound<std::decay_t<B>>::value
          || nico_is_vec_arr_bound<std::decay_t<B>>::value> {};

  template <typename R>
  struct nico_is_2d_vec_array_ret
      : std::integral_constant<bool,
          std::is_same<std::decay_t<R>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
          || std::is_same<std::decay_t<R>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value
          || std::is_same<std::decay_t<R>, std::vector<std::vector<stan::math::var_value<double>>>>::value> {};

  static inline stan::math::var nico_read_mat_var(
      const matrix_t& m, const Eigen::Index r, const Eigen::Index c) {
    const auto& sm = reinterpret_cast<const nico_mst_t&>(m);
    if (sm.nico_in_rows()) {
      stan::math::var_value<double> el;
      if (::nico::auto_chunking::element_of_a_matrix_held_in_rows(m, r, c, el)) {
        return el;
      }
    }
    if (sm.nico_in_columns()) {
      const vector_t col = ::nico::auto_chunking::column_of_a_matrix(m, c);
      return ::nico::auto_chunking::element_of_a_held_vector(col, r);
    }
    return m.coeff(r, c);
  }

  template <bool Jacobian, bool P0IsMat, bool P1IsMat, typename Fn>
  struct nico_matrix_array_permat_bounds_constrain_vari : public stan::math::vari {
    Fn fn_;
    long n_mats_;
    long n_free_;
    long mat_rows_;
    long mat_cols_;
    bool from_nuisance_;
    size_t saved_pos_;
    const stan::math::var* in_vars_;
    stan::math::vari** in_vis_;
    stan::math::vari** out_vis_;
    int p0_mode_;
    const double* p0_vals_;
    stan::math::vari** p0_vis_;
    int p1_mode_;
    const double* p1_vals_;
    stan::math::vari** p1_vis_;

    nico_matrix_array_permat_bounds_constrain_vari(
        double val, Fn fn, long n_mats, long n_free, long mat_rows,
        long mat_cols, bool from_nuisance, size_t saved_pos,
        const stan::math::var* in_vars, stan::math::vari** in_vis,
        stan::math::vari** out_vis,
        int p0_mode, const double* p0_vals, stan::math::vari** p0_vis,
        int p1_mode, const double* p1_vals, stan::math::vari** p1_vis)
        : stan::math::vari(val),
          fn_(fn),
          n_mats_(n_mats),
          n_free_(n_free),
          mat_rows_(mat_rows),
          mat_cols_(mat_cols),
          from_nuisance_(from_nuisance),
          saved_pos_(saved_pos),
          in_vars_(in_vars),
          in_vis_(in_vis),
          out_vis_(out_vis),
          p0_mode_(p0_mode),
          p0_vals_(p0_vals),
          p0_vis_(p0_vis),
          p1_mode_(p1_mode),
          p1_vals_(p1_vals),
          p1_vis_(p1_vis) {}

    void chain() final {
      using var_vec_t = Eigen::Matrix<stan::math::var, -1, 1>;
      using var_mat_t = Eigen::Matrix<stan::math::var, -1, -1>;
      const double lp_seed = Jacobian ? this->adj_ : 0.0;
      const long elems = mat_rows_ * mat_cols_;
      auto run_chunk = [&](const long first, const long count) {
        NICO_STANS_OWN_BODY
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
        if (from_nuisance_ && count > 0) {
          auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          if (block != nullptr && block->gradient != nullptr) {
            ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                block->gradient + saved_pos_ + static_cast<size_t>(first) * static_cast<size_t>(n_free_),
                count * n_free_);
          }
        }
#endif
        for (long i = first; i < first + count; i++) {
          stan::math::vari** const row_vis = out_vis_ + i * elems;
          bool mat_nonzero = (lp_seed != 0.0);
          if (!mat_nonzero) {
            for (long e = 0; e < elems; e++) {
              if (row_vis[e]->adj_ != 0.0) {
                mat_nonzero = true;
                break;
              }
            }
          }
          if (!mat_nonzero) continue;
          stan::math::nested_rev_autodiff nested;
          stan::math::arena_matrix<var_vec_t> u_loc(n_free_);
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos_
                                + static_cast<size_t>(i) * static_cast<size_t>(n_free_);
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p]);
            }
#endif
          } else if (in_vars_ != nullptr) {
            const stan::math::var* src = in_vars_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p].vi_->val_);
            }
          } else {
            stan::math::vari** const src = in_vis_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) {
              new (&u_loc.coeffRef(p)) stan::math::var(src[p]->val_);
            }
          }
          const long p0_off = (p0_mode_ == 3) ? (i * elems) : 0L;
          const long p1_off = (p1_mode_ == 3) ? (i * elems) : 0L;
          auto make_p0 = [&]() {
            if constexpr (P0IsMat) {
              stan::math::arena_matrix<var_mat_t> m(mat_rows_, mat_cols_);
              const double* pv = p0_vals_ + p0_off;
              for (long e = 0; e < elems; e++) {
                new (&m.data()[e]) stan::math::var(pv[e]);
              }
              return m;
            } else {
              return stan::math::var(p0_vals_ != nullptr ? p0_vals_[0] : 0.0);
            }
          };
          auto make_p1 = [&]() {
            if constexpr (P1IsMat) {
              stan::math::arena_matrix<var_mat_t> m(mat_rows_, mat_cols_);
              const double* pv = p1_vals_ + p1_off;
              for (long e = 0; e < elems; e++) {
                new (&m.data()[e]) stan::math::var(pv[e]);
              }
              return m;
            } else {
              return stan::math::var(p1_vals_ != nullptr ? p1_vals_[0] : 0.0);
            }
          };
          auto p0_loc = make_p0();
          auto p1_loc = make_p1();
          stan::math::var lp_loc(0.0);
          const var_mat_t mat_loc = fn_(u_loc, p0_loc, p1_loc, lp_loc);
          if constexpr (Jacobian) {
            if (lp_loc.vi_ != nullptr) lp_loc.vi_->adj_ += lp_seed;
          }
          for (long e = 0; e < elems; e++) {
            const double a = row_vis[e]->adj_;
            if (a != 0.0 && mat_loc.data()[e].vi_ != nullptr) {
              mat_loc.data()[e].vi_->adj_ += a;
            }
          }
          stan::math::grad();
          if (p0_vis_ != nullptr) {
            if constexpr (P0IsMat) {
              stan::math::vari** const dst = p0_vis_ + p0_off;
              for (long e = 0; e < elems; e++) {
                if (dst[e] != nullptr) dst[e]->adj_ += p0_loc.data()[e].adj();
              }
            } else {
              if (p0_vis_[0] != nullptr) p0_vis_[0]->adj_ += p0_loc.adj();
            }
          }
          if (p1_vis_ != nullptr) {
            if constexpr (P1IsMat) {
              stan::math::vari** const dst = p1_vis_ + p1_off;
              for (long e = 0; e < elems; e++) {
                if (dst[e] != nullptr) dst[e]->adj_ += p1_loc.data()[e].adj();
              }
            } else {
              if (p1_vis_[0] != nullptr) p1_vis_[0]->adj_ += p1_loc.adj();
            }
          }
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            double* dst = block->gradient + saved_pos_
                          + static_cast<size_t>(i) * static_cast<size_t>(n_free_);
            for (long p = 0; p < n_free_; p++) dst[p] += u_loc.coeff(p).adj();
#endif
          } else if (in_vars_ != nullptr) {
            const stan::math::var* dst = in_vars_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) dst[p].vi_->adj_ += u_loc.coeff(p).adj();
          } else {
            stan::math::vari** const dst = in_vis_ + i * n_free_;
            for (long p = 0; p < n_free_; p++) dst[p]->adj_ += u_loc.coeff(p).adj();
          }
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats_, run_chunk);
    }
  };

  template <typename B>
  inline bool nico_stage_mat_bound(
      const B& b, const size_t vecsize, const Eigen::Index mr, const Eigen::Index mc,
      int& mode_out, const double*& vals_out, stan::math::vari**& vis_out) {
    using BD = std::decay_t<B>;
    auto& mem = stan::math::ChainableStack::instance_->memalloc_;
    const size_t elems = static_cast<size_t>(mr) * static_cast<size_t>(mc);
    if constexpr (stan::is_stan_scalar<BD>::value) {
      mode_out = 1;
      double* v = mem.alloc_array<double>(1);
      v[0] = stan::math::value_of(b);
      vals_out = v;
      if constexpr (std::is_same<BD, stan::math::var>::value) {
        stan::math::vari** vi = mem.alloc_array<stan::math::vari*>(1);
        vi[0] = static_cast<stan::math::vari*>(b.vi_);
        vis_out = vi;
      } else {
        vis_out = nullptr;
      }
      return true;
    } else if constexpr (nico_is_mat_bound<BD>::value) {
      if (b.rows() != mr || b.cols() != mc) return false;
      mode_out = 2;
      double* v = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<Eigen::Index>(elems));
      vals_out = v;
      if constexpr (std::is_same<BD, matrix_t>::value) {
        stan::math::vari** vi = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(elems));
        vis_out = vi;
        for (Eigen::Index c = 0; c < mc; c++) {
          for (Eigen::Index r = 0; r < mr; r++) {
            const stan::math::var el = nico_read_mat_var(b, r, c);
            const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(mr) + static_cast<size_t>(r);
            v[idx] = el.val();
            vi[idx] = static_cast<stan::math::vari*>(el.vi_);
          }
        }
      } else {
        vis_out = nullptr;
        for (size_t e = 0; e < elems; e++) v[e] = b.data()[e];
      }
      return true;
    } else if constexpr (nico_is_mat_arr_bound<BD>::value) {
      if (b.size() != vecsize) return false;
      for (size_t i = 0; i < vecsize; i++) {
        if (b[i].rows() != mr || b[i].cols() != mc) return false;
      }
      mode_out = 3;
      const size_t total = vecsize * elems;
      double* v = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<Eigen::Index>(total));
      vals_out = v;
      if constexpr (std::is_same<BD, std::vector<matrix_t>>::value) {
        stan::math::vari** vi = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(total));
        vis_out = vi;
        for (size_t i = 0; i < vecsize; i++) {
          const size_t base = i * elems;
          for (Eigen::Index c = 0; c < mc; c++) {
            for (Eigen::Index r = 0; r < mr; r++) {
              const stan::math::var el = nico_read_mat_var(b[i], r, c);
              const size_t idx = base + static_cast<size_t>(c) * static_cast<size_t>(mr)
                                 + static_cast<size_t>(r);
              v[idx] = el.val();
              vi[idx] = static_cast<stan::math::vari*>(el.vi_);
            }
          }
        }
      } else {
        vis_out = nullptr;
        for (size_t i = 0; i < vecsize; i++) {
          const size_t base = i * elems;
          const double* src = b[i].data();
          for (size_t e = 0; e < elems; e++) v[base + e] = src[e];
        }
      }
      return true;
    } else {
      return false;
    }
  }

  //// -------------------------------------------------------------------------------------
  //// Populate a matrix of stan::math::var_value<double> from arena vari pointers,
  //// holding rows or columns deferred whenever Eigen::DenseStorage would wait
  inline void nico_populate_var_matrix_from_vis(
      Eigen::Matrix<stan::math::var_value<double>, -1, -1>& out_mat,
      stan::math::vari* const* const row_vis,
      const Eigen::Index mr,
      const Eigen::Index mc) {

        const Eigen::Index elems = mr * mc;
        if (mc > mr && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(elems)) && ::nico::auto_chunking::buffer_can_wait(mc)) {
              stan::math::var_value<double>* const out_vars
                  = ::nico::auto_chunking::vars_kept_for_a_read(elems);
              for (Eigen::Index e = 0; e < elems; e++) {
                    out_vars[e] = stan::math::var_value<double>(row_vis[e]);
              }
              auto& sout = reinterpret_cast<nico_mst_t&>(out_mat);
              sout.nico_wait_in_rows(
                  mr,
                  mc);
              for (Eigen::Index r = 0; r < mr; r++) {
                    const std::uintptr_t op_r = ::nico::auto_chunking::hold_a_read_of_the_parameters(
                        out_vars + r,
                        mc,
                        mr);
                    ::nico::auto_chunking::operation_is_shared(op_r);
                    sout.nico_hold_the_row(
                        r,
                        op_r);
              }
              return;
        }
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(elems)) && ::nico::auto_chunking::columns_can_wait(mr)) {
              stan::math::var_value<double>* const out_vars
                  = ::nico::auto_chunking::vars_kept_for_a_read(elems);
              for (Eigen::Index e = 0; e < elems; e++) {
                    out_vars[e] = stan::math::var_value<double>(row_vis[e]);
              }
              auto& sout = reinterpret_cast<nico_mst_t&>(out_mat);
              sout.nico_wait(
                  mr,
                  mc);
              for (Eigen::Index c = 0; c < mc; c++) {
                    const std::uintptr_t op_c = ::nico::auto_chunking::hold_a_read_of_the_parameters(
                        out_vars + c * mr,
                        mr,
                        1);
                    ::nico::auto_chunking::operation_is_shared(op_c);
                    sout.nico_hold_the_column(
                        c,
                        op_c);
              }
              return;
        }
        out_mat.resize(
            mr,
            mc);
        stan::math::var_value<double>* const dst = out_mat.data();
        for (Eigen::Index e = 0; e < elems; e++) {
              dst[e] = stan::math::var_value<double>(row_vis[e]);
        }

  }

  //// -------------------------------------------------------------------------------------
  //// Populate a 1D container of stan::math::var_value<double> from arena vari pointers,
  //// holding deferred whenever Eigen::DenseStorage would wait on resize
  template <typename VecT>
  inline void nico_populate_var_1d_from_vis(
      VecT& out_vec,
      stan::math::vari* const* const elem_vis,
      const Eigen::Index len) {

        using V = std::decay_t<VecT>;
        if constexpr (std::is_same<V, std::vector<stan::math::var_value<double>>>::value) {
              out_vec.resize(static_cast<std::size_t>(len));
              stan::math::var_value<double>* const dst = out_vec.data();
              for (Eigen::Index e = 0; e < len; e++) {
                    dst[e] = stan::math::var_value<double>(elem_vis[e]);
              }
        } else if (::nico::auto_chunking::buffer_can_wait(len)) {
              stan::math::var_value<double>* const out_vars
                  = ::nico::auto_chunking::vars_kept_for_a_read(len);
              for (Eigen::Index e = 0; e < len; e++) {
                    out_vars[e] = stan::math::var_value<double>(elem_vis[e]);
              }
              const std::uintptr_t op_v = ::nico::auto_chunking::hold_a_read_of_the_parameters(
                  out_vars,
                  len,
                  1);
              ::nico::auto_chunking::operation_is_shared(op_v);
              if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                    reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out_vec)
                        .nico_hold(
                            op_v,
                            len);
              } else {
                    reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(out_vec)
                        .nico_hold(
                            op_v,
                            len);
              }
        } else {
              out_vec.resize(len);
              stan::math::var_value<double>* const dst = out_vec.data();
              for (Eigen::Index e = 0; e < len; e++) {
                    dst[e] = stan::math::var_value<double>(elem_vis[e]);
              }
        }

  }

  template <bool Jacobian, typename Ret, typename B0, typename B1, typename LP, typename Fn>
  __attribute__((noinline)) inline bool nico_try_read_constrain_matrix_array_permat_bounds(
      LP& lp, const size_t vecsize, const Eigen::Index mr, const Eigen::Index mc,
      const B0& b0, const B1& b1, const bool has_b1, Fn fn, std::decay_t<Ret>& out_ret) {
    if (vecsize == 0 || mr < 1 || mc < 1) {
      return false;
    }
    const Eigen::Index n_free = mr * mc;
    const size_t total_free = vecsize * static_cast<size_t>(n_free);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(vecsize))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    if (saved_pos + total_free > this->r_size_) return false;
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    int p0_mode = 0, p1_mode = 0;
    const double* p0_vals = nullptr;
    const double* p1_vals = nullptr;
    stan::math::vari** p0_vis = nullptr;
    stan::math::vari** p1_vis = nullptr;
    if (!nico_stage_mat_bound(b0, vecsize, mr, mc, p0_mode, p0_vals, p0_vis)) {
      return false;
    }
    if (has_b1) {
      if (!nico_stage_mat_bound(b1, vecsize, mr, mc, p1_mode, p1_vals, p1_vis)) {
        return false;
      }
    }
    constexpr bool P0IsMat = !stan::is_stan_scalar<std::decay_t<B0>>::value;
    constexpr bool P1IsMat = !stan::is_stan_scalar<std::decay_t<B1>>::value;
    const stan::math::var* base_ptr
        = from_nuisance ? nullptr : &scalar_ptr_increment(total_free);
    if (from_nuisance) {
      this->pos_r_ += total_free;
    }
    const size_t elems = static_cast<size_t>(mr) * static_cast<size_t>(mc);
    const size_t total_out = vecsize * elems;
    stan::math::vari** out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_out));
    double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(n_free);
    double lp_total = 0.0;
    auto fwd_chunk = [&](const long first, const long count) {
      NICO_STANS_OWN_BODY
      for (long i = first; i < first + count; i++) {
        if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
          const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          const double* src = block->values + saved_pos
                              + static_cast<size_t>(i) * static_cast<size_t>(n_free);
          std::memcpy(u_buf, src, static_cast<size_t>(n_free) * sizeof(double));
#endif
        } else {
          const stan::math::var* src = base_ptr + static_cast<size_t>(i) * static_cast<size_t>(n_free);
          for (Eigen::Index p = 0; p < n_free; p++) u_buf[p] = src[p].val();
        }
        Eigen::Map<const Eigen::Matrix<double, -1, 1>> u_d(u_buf, n_free);
        const size_t p0_off = (p0_mode == 3) ? (static_cast<size_t>(i) * elems) : 0;
        const size_t p1_off = (p1_mode == 3) ? (static_cast<size_t>(i) * elems) : 0;
        auto get_p0 = [&]() {
          if constexpr (P0IsMat) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(p0_vals + p0_off, mr, mc);
          } else {
            return p0_vals != nullptr ? p0_vals[0] : 0.0;
          }
        };
        auto get_p1 = [&]() {
          if constexpr (P1IsMat) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(p1_vals + p1_off, mr, mc);
          } else {
            return p1_vals != nullptr ? p1_vals[0] : 0.0;
          }
        };
        double lp_loc = 0.0;
        const Eigen::Matrix<double, -1, -1> mat_d = fn(u_d, get_p0(), get_p1(), lp_loc);
        if constexpr (Jacobian) lp_total += lp_loc;
        stan::math::vari** const row_vis = out_vis + static_cast<size_t>(i) * elems;
        for (size_t e = 0; e < elems; e++) {
          row_vis[e] = new stan::math::vari(mat_d.data()[e], false);
        }
      }
    };
    ::nico::auto_chunking::for_each_chunk(static_cast<long>(vecsize), fwd_chunk);
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(vecsize), n_free);
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(vecsize), n_free);
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(total_free));
        for (size_t p = 0; p < total_free; p++) kept_in_vis[p] = base_ptr[p].vi_;
      }
    }
    auto* vi = new nico_matrix_array_permat_bounds_constrain_vari<Jacobian, P0IsMat, P1IsMat, Fn>(
        lp_total, fn, static_cast<long>(vecsize), static_cast<long>(n_free),
        static_cast<long>(mr), static_cast<long>(mc),
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_mode, p0_vals, p0_vis, p1_mode, p1_vals, p1_vis);
    if constexpr (Jacobian) {
      lp += stan::math::var(vi);
    }
    out_ret.resize(vecsize);
    {
      NICO_STANS_OWN_BODY
      for (std::size_t i = 0; i < vecsize; i++) {
        stan::math::vari** const row_vis = out_vis + i * elems;
        nico_populate_var_matrix_from_vis(
            out_ret[i],
            row_vis,
            mr,
            mc);
      }
    }
    return true;
  }

  template <typename V1D>
  static inline stan::math::var nico_read_1d_var_elem(const V1D& v, const Eigen::Index idx) {
    using VD = std::decay_t<V1D>;
    if constexpr (std::is_same<VD, vector_t>::value) {
      if (::nico::auto_chunking::element_is_the_engines(v)) {
        return ::nico::auto_chunking::element_of_a_held_vector(v, idx);
      }
      const auto& st = reinterpret_cast<const nico_vst_t&>(v);
      if (st.nico_is_a_nuisance()) {
        const size_t npos = st.nico_nuisance_position();
        return ::nico::auto_chunking::is_col_array_row_pos(npos)
                   ? ::nico::auto_chunking::col_array_element_at(npos, idx)
                   : ::nico::auto_chunking::nuisance_value(npos + static_cast<size_t>(idx));
      }
      return v.coeff(idx);
    } else if constexpr (std::is_same<VD, row_vector_t>::value) {
      if (::nico::auto_chunking::element_is_the_engines(v)) {
        return ::nico::auto_chunking::element_of_a_held_vector(v, idx);
      }
      using nico_rst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
      const auto& st = reinterpret_cast<const nico_rst_t&>(v);
      if (st.nico_is_a_nuisance_row()) {
        const size_t npos = st.nico_nuisance_position();
        return ::nico::auto_chunking::is_col_array_row_pos(npos)
                   ? ::nico::auto_chunking::col_array_element_at(npos, idx)
                   : ::nico::auto_chunking::nuisance_value(npos + static_cast<size_t>(idx));
      }
      return v.coeff(idx);
    } else {
      if (::nico::auto_chunking::element_is_the_engines(v)) {
        return ::nico::auto_chunking::element_of_a_held_vector(v, idx);
      }
      if (::nico::auto_chunking::is_a_nuisance_array(v)) {
        const size_t npos = ::nico::auto_chunking::nuisance_position_of_array(v);
        return ::nico::auto_chunking::is_col_array_row_pos(npos)
                   ? ::nico::auto_chunking::col_array_element_at(npos, idx)
                   : ::nico::auto_chunking::nuisance_value(npos + static_cast<size_t>(idx));
      }
      return v[static_cast<size_t>(idx)];
    }
  }

  template <typename B>
  inline bool nico_stage_vec_arr_bound(
      const B& b, const size_t vecsize, const Eigen::Index k_dim,
      int& mode_out, const double*& vals_out, stan::math::vari**& vis_out) {
    using BD = std::decay_t<B>;
    auto& mem = stan::math::ChainableStack::instance_->memalloc_;
    const size_t elems = static_cast<size_t>(k_dim);
    if constexpr (stan::is_stan_scalar<BD>::value) {
      mode_out = 1;
      double* v = mem.alloc_array<double>(1);
      v[0] = stan::math::value_of(b);
      vals_out = v;
      if constexpr (std::is_same<BD, stan::math::var>::value) {
        stan::math::vari** vi = mem.alloc_array<stan::math::vari*>(1);
        vi[0] = static_cast<stan::math::vari*>(b.vi_);
        vis_out = vi;
      } else {
        vis_out = nullptr;
      }
      return true;
    } else if constexpr (nico_is_1d_bound<BD>::value) {
      if (static_cast<Eigen::Index>(b.size()) != k_dim) return false;
      mode_out = 2;
      double* v = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<Eigen::Index>(elems));
      vals_out = v;
      if constexpr (stan::is_constant<BD>::value) {
        vis_out = nullptr;
        for (Eigen::Index e = 0; e < k_dim; e++) {
          if constexpr (std::is_same<BD, std::vector<double>>::value) {
            v[e] = b[static_cast<size_t>(e)];
          } else {
            v[e] = b.coeff(e);
          }
        }
      } else {
        stan::math::vari** vi = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(elems));
        vis_out = vi;
        for (Eigen::Index e = 0; e < k_dim; e++) {
          const stan::math::var el = nico_read_1d_var_elem(b, e);
          v[e] = el.val();
          vi[e] = static_cast<stan::math::vari*>(el.vi_);
        }
      }
      return true;
    } else if constexpr (nico_is_vec_arr_bound<BD>::value) {
      if (b.size() != vecsize) return false;
      for (size_t i = 0; i < vecsize; i++) {
        if (static_cast<Eigen::Index>(b[i].size()) != k_dim) return false;
      }
      mode_out = 3;
      const size_t total = vecsize * elems;
      double* v = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<Eigen::Index>(total));
      vals_out = v;
      if constexpr (stan::is_constant<BD>::value) {
        vis_out = nullptr;
        for (size_t i = 0; i < vecsize; i++) {
          const size_t base = i * elems;
          for (Eigen::Index e = 0; e < k_dim; e++) {
            if constexpr (std::is_same<BD, std::vector<std::vector<double>>>::value) {
              v[base + static_cast<size_t>(e)] = b[i][static_cast<size_t>(e)];
            } else {
              v[base + static_cast<size_t>(e)] = b[i].coeff(e);
            }
          }
        }
      } else {
        stan::math::vari** vi = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(total));
        vis_out = vi;
        for (size_t i = 0; i < vecsize; i++) {
          const size_t base = i * elems;
          for (Eigen::Index e = 0; e < k_dim; e++) {
            const stan::math::var el = nico_read_1d_var_elem(b[i], e);
            v[base + static_cast<size_t>(e)] = el.val();
            vi[base + static_cast<size_t>(e)] = static_cast<stan::math::vari*>(el.vi_);
          }
        }
      }
      return true;
    } else {
      return false;
    }
  }

  template <bool Jacobian, typename Ret, typename B0, typename B1, typename LP, typename Fn>
  __attribute__((noinline)) inline bool nico_try_read_constrain_vec_array_pervec_bounds(
      LP& lp, const size_t vecsize, const Eigen::Index k_dim,
      const B0& b0, const B1& b1, const bool has_b1, Fn fn, std::decay_t<Ret>& out_ret) {
    if (vecsize == 0 || k_dim < 1) {
      return false;
    }
    const size_t total_free = vecsize * static_cast<size_t>(k_dim);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(vecsize))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    if (saved_pos + total_free > this->r_size_) return false;
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    int p0_mode = 0, p1_mode = 0;
    const double* p0_vals = nullptr;
    const double* p1_vals = nullptr;
    stan::math::vari** p0_vis = nullptr;
    stan::math::vari** p1_vis = nullptr;
    if (!nico_stage_vec_arr_bound(b0, vecsize, k_dim, p0_mode, p0_vals, p0_vis)) {
      return false;
    }
    if (has_b1) {
      if (!nico_stage_vec_arr_bound(b1, vecsize, k_dim, p1_mode, p1_vals, p1_vis)) {
        return false;
      }
    }
    constexpr bool P0IsMat = !stan::is_stan_scalar<std::decay_t<B0>>::value;
    constexpr bool P1IsMat = !stan::is_stan_scalar<std::decay_t<B1>>::value;
    const stan::math::var* base_ptr
        = from_nuisance ? nullptr : &scalar_ptr_increment(total_free);
    if (from_nuisance) {
      this->pos_r_ += total_free;
    }
    const size_t elems = static_cast<size_t>(k_dim);
    const size_t total_out = vecsize * elems;
    stan::math::vari** out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_out));
    double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(k_dim);
    double lp_total = 0.0;
    auto fwd_chunk = [&](const long first, const long count) {
      NICO_STANS_OWN_BODY
      for (long i = first; i < first + count; i++) {
        if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
          const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          const double* src = block->values + saved_pos + static_cast<size_t>(i) * elems;
          std::memcpy(u_buf, src, elems * sizeof(double));
#endif
        } else {
          const stan::math::var* src = base_ptr + static_cast<size_t>(i) * elems;
          for (Eigen::Index p = 0; p < k_dim; p++) u_buf[p] = src[p].val();
        }
        Eigen::Map<const Eigen::Matrix<double, -1, 1>> u_d(u_buf, k_dim);
        const size_t p0_off = (p0_mode == 3) ? (static_cast<size_t>(i) * elems) : 0;
        const size_t p1_off = (p1_mode == 3) ? (static_cast<size_t>(i) * elems) : 0;
        auto get_p0 = [&]() {
          if constexpr (P0IsMat) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(p0_vals + p0_off, k_dim, 1);
          } else {
            return p0_vals != nullptr ? p0_vals[0] : 0.0;
          }
        };
        auto get_p1 = [&]() {
          if constexpr (P1IsMat) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(p1_vals + p1_off, k_dim, 1);
          } else {
            return p1_vals != nullptr ? p1_vals[0] : 0.0;
          }
        };
        double lp_loc = 0.0;
        const Eigen::Matrix<double, -1, -1> mat_d = fn(u_d, get_p0(), get_p1(), lp_loc);
        if constexpr (Jacobian) lp_total += lp_loc;
        stan::math::vari** const row_vis = out_vis + static_cast<size_t>(i) * elems;
        for (size_t e = 0; e < elems; e++) {
          row_vis[e] = new stan::math::vari(mat_d.data()[e], false);
        }
      }
    };
    ::nico::auto_chunking::for_each_chunk(static_cast<long>(vecsize), fwd_chunk);
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(vecsize), k_dim);
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(vecsize), k_dim);
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(total_free));
        for (size_t p = 0; p < total_free; p++) kept_in_vis[p] = base_ptr[p].vi_;
      }
    }
    auto* vi = new nico_matrix_array_permat_bounds_constrain_vari<Jacobian, P0IsMat, P1IsMat, Fn>(
        lp_total, fn, static_cast<long>(vecsize), static_cast<long>(k_dim),
        static_cast<long>(k_dim), 1L,
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_mode, p0_vals, p0_vis, p1_mode, p1_vals, p1_vis);
    if constexpr (Jacobian) {
      lp += stan::math::var(vi);
    }
    stan::math::var* const out_vars = ::nico::auto_chunking::vars_kept_for_a_read(
        static_cast<Eigen::Index>(total_out));
    for (size_t idx = 0; idx < total_out; idx++) {
      out_vars[idx] = stan::math::var(out_vis[idx]);
    }
    auto* col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(elems));
    for (Eigen::Index c = 0; c < k_dim; c++) {
      col_ops[c] = ::nico::auto_chunking::hold_a_read_of_the_parameters(
          out_vars + c, static_cast<Eigen::Index>(vecsize), k_dim);
    }
    out_ret.resize(vecsize);
    using Elem = std::decay_t<value_type_t<Ret>>;
    if constexpr (std::is_same<Elem, std::vector<T>>::value) {
      ::nico::auto_chunking::hold_column_array_fast(
          out_ret, static_cast<Eigen::Index>(vecsize), k_dim, col_ops);
    } else {
      ::nico::auto_chunking::hold_column_array_fast(
          out_ret.data(), static_cast<Eigen::Index>(vecsize), k_dim, col_ops);
    }
    return true;
  }

  template <bool Jacobian, bool P0IsMat, bool P1IsMat, typename Fn>
  struct nico_matrix_slices_bounds_constrain_vari : public stan::math::vari {
    Fn fn_;
    long rows_;
    long cols_;
    bool by_col_;
    bool from_nuisance_;
    size_t saved_pos_;
    const stan::math::var* in_vars_;
    stan::math::vari** in_vis_;
    stan::math::vari** out_vis_;
    const double* p0_vals_;
    stan::math::vari** p0_vis_;
    const double* p1_vals_;
    stan::math::vari** p1_vis_;

    nico_matrix_slices_bounds_constrain_vari(
        double val, Fn fn, long rows, long cols, bool by_col,
        bool from_nuisance, size_t saved_pos,
        const stan::math::var* in_vars, stan::math::vari** in_vis,
        stan::math::vari** out_vis,
        const double* p0_vals, stan::math::vari** p0_vis,
        const double* p1_vals, stan::math::vari** p1_vis)
        : stan::math::vari(val),
          fn_(fn),
          rows_(rows),
          cols_(cols),
          by_col_(by_col),
          from_nuisance_(from_nuisance),
          saved_pos_(saved_pos),
          in_vars_(in_vars),
          in_vis_(in_vis),
          out_vis_(out_vis),
          p0_vals_(p0_vals),
          p0_vis_(p0_vis),
          p1_vals_(p1_vals),
          p1_vis_(p1_vis) {}

    void chain() final {
      using var_vec_t = Eigen::Matrix<stan::math::var, -1, 1>;
      const double lp_seed = Jacobian ? this->adj_ : 0.0;
      const long n_slices = by_col_ ? cols_ : rows_;
      const long slice_len = by_col_ ? rows_ : cols_;
      const long elem_stride = by_col_ ? 1L : rows_;
      const long slice_stride = by_col_ ? rows_ : 1L;
      double p0_scalar_adj = 0.0;
      double p1_scalar_adj = 0.0;
      auto run_chunk = [&](const long first, const long count) {
        NICO_STANS_OWN_BODY
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
        if (from_nuisance_ && count > 0 && rows_ > 0 && cols_ > 0) {
          auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          if (block != nullptr && block->gradient != nullptr) {
            if (by_col_) {
              ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                  block->gradient + saved_pos_ + static_cast<size_t>(first) * static_cast<size_t>(rows_),
                  count * rows_);
            } else {
              for (long c = 0; c < cols_; c++) {
                ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                    block->gradient + saved_pos_ + static_cast<size_t>(c) * static_cast<size_t>(rows_)
                        + static_cast<size_t>(first),
                    count);
              }
            }
          }
        }
#endif
        for (long i = first; i < first + count; i++) {
          const long base_idx = i * slice_stride;
          bool slice_nonzero = (lp_seed != 0.0);
          if (!slice_nonzero) {
            for (long k = 0; k < slice_len; k++) {
              if (out_vis_[base_idx + k * elem_stride]->adj_ != 0.0) {
                slice_nonzero = true;
                break;
              }
            }
          }
          if (!slice_nonzero) continue;
          stan::math::nested_rev_autodiff nested;
          stan::math::arena_matrix<var_vec_t> u_loc(slice_len);
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* bvals = block->values + saved_pos_;
            for (long k = 0; k < slice_len; k++) {
              new (&u_loc.coeffRef(k)) stan::math::var(bvals[base_idx + k * elem_stride]);
            }
#endif
          } else if (in_vars_ != nullptr) {
            for (long k = 0; k < slice_len; k++) {
              new (&u_loc.coeffRef(k)) stan::math::var(in_vars_[base_idx + k * elem_stride].vi_->val_);
            }
          } else {
            for (long k = 0; k < slice_len; k++) {
              new (&u_loc.coeffRef(k)) stan::math::var(in_vis_[base_idx + k * elem_stride]->val_);
            }
          }
          auto make_p0 = [&]() {
            if constexpr (P0IsMat) {
              stan::math::arena_matrix<var_vec_t> v(slice_len);
              for (long k = 0; k < slice_len; k++) {
                new (&v.coeffRef(k)) stan::math::var(p0_vals_[base_idx + k * elem_stride]);
              }
              return v;
            } else {
              return stan::math::var(p0_vals_ != nullptr ? p0_vals_[0] : 0.0);
            }
          };
          auto make_p1 = [&]() {
            if constexpr (P1IsMat) {
              stan::math::arena_matrix<var_vec_t> v(slice_len);
              for (long k = 0; k < slice_len; k++) {
                new (&v.coeffRef(k)) stan::math::var(p1_vals_[base_idx + k * elem_stride]);
              }
              return v;
            } else {
              return stan::math::var(p1_vals_ != nullptr ? p1_vals_[0] : 0.0);
            }
          };
          auto p0_loc = make_p0();
          auto p1_loc = make_p1();
          stan::math::var lp_loc(0.0);
          const var_vec_t out_loc = fn_(u_loc, p0_loc, p1_loc, lp_loc);
          if constexpr (Jacobian) {
            if (lp_loc.vi_ != nullptr) lp_loc.vi_->adj_ += lp_seed;
          }
          for (long k = 0; k < slice_len; k++) {
            const double a = out_vis_[base_idx + k * elem_stride]->adj_;
            if (a != 0.0 && out_loc.coeff(k).vi_ != nullptr) {
              out_loc.coeff(k).vi_->adj_ += a;
            }
          }
          stan::math::grad();
          if (p0_vis_ != nullptr) {
            if constexpr (P0IsMat) {
              for (long k = 0; k < slice_len; k++) {
                stan::math::vari* dvi = p0_vis_[base_idx + k * elem_stride];
                if (dvi != nullptr) dvi->adj_ += p0_loc.coeff(k).adj();
              }
            } else {
              p0_scalar_adj += p0_loc.adj();
            }
          }
          if (p1_vis_ != nullptr) {
            if constexpr (P1IsMat) {
              for (long k = 0; k < slice_len; k++) {
                stan::math::vari* dvi = p1_vis_[base_idx + k * elem_stride];
                if (dvi != nullptr) dvi->adj_ += p1_loc.coeff(k).adj();
              }
            } else {
              p1_scalar_adj += p1_loc.adj();
            }
          }
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            double* bgrad = block->gradient + saved_pos_;
            for (long k = 0; k < slice_len; k++) {
              bgrad[base_idx + k * elem_stride] += u_loc.coeff(k).adj();
            }
#endif
          } else if (in_vars_ != nullptr) {
            for (long k = 0; k < slice_len; k++) {
              in_vars_[base_idx + k * elem_stride].vi_->adj_ += u_loc.coeff(k).adj();
            }
          } else {
            for (long k = 0; k < slice_len; k++) {
              in_vis_[base_idx + k * elem_stride]->adj_ += u_loc.coeff(k).adj();
            }
          }
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_slices, run_chunk);
      if constexpr (!P0IsMat) {
        if (p0_vis_ != nullptr && p0_vis_[0] != nullptr) p0_vis_[0]->adj_ += p0_scalar_adj;
      }
      if constexpr (!P1IsMat) {
        if (p1_vis_ != nullptr && p1_vis_[0] != nullptr) p1_vis_[0]->adj_ += p1_scalar_adj;
      }
    }
  };

  template <bool Jacobian, typename B0, typename B1, typename LP, typename Fn>
  __attribute__((noinline)) inline bool nico_try_read_constrain_matrix_slices_bounds(
      LP& lp, const Eigen::Index rows, const Eigen::Index cols,
      const B0& b0, const B1& b1, const bool has_b1, Fn fn, matrix_t& out_mat) {
    if (rows < 1 || cols < 1) return false;
    const bool cut_rows = ::nico::auto_chunking::rows_are_cut(static_cast<long>(rows));
    const bool cut_cols = ::nico::auto_chunking::rows_are_cut(static_cast<long>(cols));
    bool by_col = false;
    if (cut_cols && (cols > rows || !cut_rows)) {
      by_col = true;
    } else if (cut_rows) {
      by_col = false;
    } else {
      return false;
    }
    const long n_slices = by_col ? static_cast<long>(cols) : static_cast<long>(rows);
    const long slice_len = by_col ? static_cast<long>(rows) : static_cast<long>(cols);
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (!nico_can_chunk_read_span(total, static_cast<Eigen::Index>(n_slices))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    if (saved_pos + total > this->r_size_) return false;
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total > nuisance_size_) {
      return false;
    }
    int p0_mode = 0, p1_mode = 0;
    const double* p0_vals = nullptr;
    const double* p1_vals = nullptr;
    stan::math::vari** p0_vis = nullptr;
    stan::math::vari** p1_vis = nullptr;
    if (!nico_stage_mat_bound(b0, 1, rows, cols, p0_mode, p0_vals, p0_vis)) {
      return false;
    }
    if (has_b1) {
      if (!nico_stage_mat_bound(b1, 1, rows, cols, p1_mode, p1_vals, p1_vis)) {
        return false;
      }
    }
    constexpr bool P0IsMat = !stan::is_stan_scalar<std::decay_t<B0>>::value;
    constexpr bool P1IsMat = !stan::is_stan_scalar<std::decay_t<B1>>::value;
    const stan::math::var* base_ptr
        = from_nuisance ? nullptr : &scalar_ptr_increment(total);
    if (from_nuisance) {
      this->pos_r_ += total;
    }
    stan::math::vari** out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total));
    const long elem_stride = by_col ? 1L : static_cast<long>(rows);
    const long slice_stride = by_col ? static_cast<long>(rows) : 1L;
    double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(slice_len);
    double* const p0_buf = P0IsMat ? ::nico::auto_chunking::numbers_kept_for_a_read(slice_len) : nullptr;
    double* const p1_buf = P1IsMat ? ::nico::auto_chunking::numbers_kept_for_a_read(slice_len) : nullptr;
    double lp_total = 0.0;
    auto fwd_chunk = [&](const long first, const long count) {
      NICO_STANS_OWN_BODY
      for (long i = first; i < first + count; i++) {
        const long base_idx = i * slice_stride;
        if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
          const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          const double* bvals = block->values + saved_pos;
          for (long k = 0; k < slice_len; k++) u_buf[k] = bvals[base_idx + k * elem_stride];
#endif
        } else {
          for (long k = 0; k < slice_len; k++) u_buf[k] = base_ptr[base_idx + k * elem_stride].val();
        }
        Eigen::Map<const Eigen::Matrix<double, -1, 1>> u_d(u_buf, slice_len);
        auto get_p0 = [&]() {
          if constexpr (P0IsMat) {
            for (long k = 0; k < slice_len; k++) p0_buf[k] = p0_vals[base_idx + k * elem_stride];
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(p0_buf, slice_len);
          } else {
            return p0_vals != nullptr ? p0_vals[0] : 0.0;
          }
        };
        auto get_p1 = [&]() {
          if constexpr (P1IsMat) {
            for (long k = 0; k < slice_len; k++) p1_buf[k] = p1_vals[base_idx + k * elem_stride];
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(p1_buf, slice_len);
          } else {
            return p1_vals != nullptr ? p1_vals[0] : 0.0;
          }
        };
        double lp_loc = 0.0;
        const Eigen::Matrix<double, -1, 1> out_d = fn(u_d, get_p0(), get_p1(), lp_loc);
        if constexpr (Jacobian) lp_total += lp_loc;
        for (long k = 0; k < slice_len; k++) {
          out_vis[base_idx + k * elem_stride] = new stan::math::vari(out_d.coeff(k), false);
        }
      }
    };
    ::nico::auto_chunking::for_each_chunk(n_slices, fwd_chunk);
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(total));
        for (size_t p = 0; p < total; p++) kept_in_vis[p] = base_ptr[p].vi_;
      }
    }
    stan::math::var* const out_vars
        = ::nico::auto_chunking::vars_kept_for_a_read(static_cast<Eigen::Index>(total));
    for (size_t e = 0; e < total; e++) out_vars[e] = stan::math::var(out_vis[e]);
    auto* vi = new nico_matrix_slices_bounds_constrain_vari<Jacobian, P0IsMat, P1IsMat, Fn>(
        lp_total, fn, static_cast<long>(rows), static_cast<long>(cols), by_col,
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_vals, p0_vis, p1_vals, p1_vis);
    if constexpr (Jacobian) {
      lp += stan::math::var(vi);
    }
    auto& sout = reinterpret_cast<nico_mst_t&>(out_mat);
    if (by_col) {
      sout.nico_wait_in_rows(rows, cols);
      for (Eigen::Index r = 0; r < rows; r++) {
        const std::uintptr_t op_r = ::nico::auto_chunking::hold_a_read_of_the_parameters(
            out_vars + r, cols, rows);
        ::nico::auto_chunking::operation_is_shared(op_r);
        sout.nico_hold_the_row(r, op_r);
      }
    } else {
      sout.nico_wait(rows, cols);
      for (Eigen::Index c = 0; c < cols; c++) {
        const std::uintptr_t op_c = ::nico::auto_chunking::hold_a_read_of_the_parameters(
            out_vars + c * rows, rows, 1);
        ::nico::auto_chunking::operation_is_shared(op_c);
        sout.nico_hold_the_column(c, op_c);
      }
    }
    return true;
  }

  template <typename B>
  inline bool nico_stage_1d_bound(
      const B& b, const Eigen::Index m,
      const double*& vals_out, stan::math::vari**& vis_out) {
    using BD = std::decay_t<B>;
    auto& mem = stan::math::ChainableStack::instance_->memalloc_;
    if constexpr (stan::is_stan_scalar<BD>::value) {
      double* v = mem.alloc_array<double>(1);
      v[0] = stan::math::value_of(b);
      vals_out = v;
      if constexpr (std::is_same<BD, stan::math::var>::value) {
        stan::math::vari** vi = mem.alloc_array<stan::math::vari*>(1);
        vi[0] = static_cast<stan::math::vari*>(b.vi_);
        vis_out = vi;
      } else {
        vis_out = nullptr;
      }
      return true;
    } else if constexpr (nico_is_1d_bound<BD>::value) {
      if (static_cast<Eigen::Index>(b.size()) != m) return false;
      double* v = ::nico::auto_chunking::numbers_kept_for_a_read(m);
      vals_out = v;
      if constexpr (stan::is_constant<BD>::value) {
        vis_out = nullptr;
        for (Eigen::Index i = 0; i < m; i++) {
          if constexpr (std::is_same<BD, std::vector<double>>::value) {
            v[i] = b[static_cast<size_t>(i)];
          } else {
            v[i] = b.coeff(i);
          }
        }
      } else {
        stan::math::vari** vi = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(m));
        vis_out = vi;
        for (Eigen::Index i = 0; i < m; i++) {
          stan::math::var el;
          if constexpr (std::is_same<BD, vector_t>::value) {
            if (::nico::auto_chunking::element_is_the_engines(b)) {
              el = ::nico::auto_chunking::element_of_a_held_vector(b, i);
            } else {
              const auto& st = reinterpret_cast<const nico_vst_t&>(b);
              if (st.nico_is_a_nuisance()) {
                const size_t npos = st.nico_nuisance_position();
                el = ::nico::auto_chunking::is_col_array_row_pos(npos)
                         ? ::nico::auto_chunking::col_array_element_at(npos, i)
                         : ::nico::auto_chunking::nuisance_value(npos + static_cast<size_t>(i));
              } else {
                el = b.coeff(i);
              }
            }
          } else if constexpr (std::is_same<BD, row_vector_t>::value) {
            if (::nico::auto_chunking::element_is_the_engines(b)) {
              el = ::nico::auto_chunking::element_of_a_held_vector(b, i);
            } else {
              using nico_rst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
              const auto& st = reinterpret_cast<const nico_rst_t&>(b);
              if (st.nico_is_a_nuisance_row()) {
                const size_t npos = st.nico_nuisance_position();
                el = ::nico::auto_chunking::is_col_array_row_pos(npos)
                         ? ::nico::auto_chunking::col_array_element_at(npos, i)
                         : ::nico::auto_chunking::nuisance_value(npos + static_cast<size_t>(i));
              } else {
                el = b.coeff(i);
              }
            }
          } else {
            if (::nico::auto_chunking::element_is_the_engines(b)) {
              el = ::nico::auto_chunking::element_of_a_held_vector(b, i);
            } else if (::nico::auto_chunking::is_a_nuisance_array(b)) {
              const size_t npos = ::nico::auto_chunking::nuisance_position_of_array(b);
              el = ::nico::auto_chunking::is_col_array_row_pos(npos)
                       ? ::nico::auto_chunking::col_array_element_at(npos, i)
                       : ::nico::auto_chunking::nuisance_value(npos + static_cast<size_t>(i));
            } else {
              el = b[static_cast<size_t>(i)];
            }
          }
          v[i] = el.val();
          vi[i] = static_cast<stan::math::vari*>(el.vi_);
        }
      }
      return true;
    } else {
      return false;
    }
  }

  template <bool Jacobian, bool P0IsVec, bool P0IsVar, bool P1IsVec, bool P1IsVar, typename Fn>
  struct nico_1d_mixed_bounds_constrain_vari : public stan::math::vari {
    Fn fn_;
    long m_;
    bool from_nuisance_;
    size_t saved_pos_;
    const stan::math::var* in_vars_;
    stan::math::vari** in_vis_;
    stan::math::vari** out_vis_;
    const double* p0_vals_;
    stan::math::vari** p0_vis_;
    const double* p1_vals_;
    stan::math::vari** p1_vis_;

    nico_1d_mixed_bounds_constrain_vari(
        double val, Fn fn, long m, bool from_nuisance, size_t saved_pos,
        const stan::math::var* in_vars, stan::math::vari** in_vis,
        stan::math::vari** out_vis,
        const double* p0_vals, stan::math::vari** p0_vis,
        const double* p1_vals, stan::math::vari** p1_vis)
        : stan::math::vari(val),
          fn_(fn),
          m_(m),
          from_nuisance_(from_nuisance),
          saved_pos_(saved_pos),
          in_vars_(in_vars),
          in_vis_(in_vis),
          out_vis_(out_vis),
          p0_vals_(p0_vals),
          p0_vis_(p0_vis),
          p1_vals_(p1_vals),
          p1_vis_(p1_vis) {}

    void chain() final {
      const double lp_seed = Jacobian ? this->adj_ : 0.0;
      double p0_scalar_adj = 0.0;
      double p1_scalar_adj = 0.0;
      auto run_chunk = [&](const long first, const long count) {
        NICO_STANS_OWN_BODY
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
        if (from_nuisance_ && count > 0) {
          auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          if (block != nullptr && block->gradient != nullptr) {
            ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                block->gradient + saved_pos_ + static_cast<size_t>(first),
                count);
          }
        }
#endif
        for (long i = first; i < first + count; i++) {
          const double a = out_vis_[i]->adj_;
          if (a == 0.0 && lp_seed == 0.0) continue;
          stan::math::nested_rev_autodiff nested;
          double u_val = 0.0;
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            u_val = block->values[saved_pos_ + static_cast<size_t>(i)];
#endif
          } else if (in_vars_ != nullptr) {
            u_val = in_vars_[i].vi_->val_;
          } else {
            u_val = in_vis_[i]->val_;
          }
          stan::math::var u_loc(u_val);
          const double p0_v = P0IsVec ? p0_vals_[i] : (p0_vals_ != nullptr ? p0_vals_[0] : 0.0);
          const double p1_v = P1IsVec ? p1_vals_[i] : (p1_vals_ != nullptr ? p1_vals_[0] : 0.0);
          auto make_p0 = [&]() {
            if constexpr (P0IsVar) return stan::math::var(p0_v);
            else return p0_v;
          };
          auto make_p1 = [&]() {
            if constexpr (P1IsVar) return stan::math::var(p1_v);
            else return p1_v;
          };
          auto p0_loc = make_p0();
          auto p1_loc = make_p1();
          stan::math::var lp_loc(0.0);
          const stan::math::var out_loc = fn_(u_loc, p0_loc, p1_loc, lp_loc);
          if constexpr (Jacobian) {
            if (lp_loc.vi_ != nullptr) lp_loc.vi_->adj_ += lp_seed;
          }
          if (a != 0.0 && out_loc.vi_ != nullptr) out_loc.vi_->adj_ += a;
          stan::math::grad();
          if constexpr (P0IsVar) {
            if (p0_vis_ != nullptr) {
              if constexpr (P0IsVec) {
                if (p0_vis_[i] != nullptr) p0_vis_[i]->adj_ += p0_loc.adj();
              } else {
                p0_scalar_adj += p0_loc.adj();
              }
            }
          }
          if constexpr (P1IsVar) {
            if (p1_vis_ != nullptr) {
              if constexpr (P1IsVec) {
                if (p1_vis_[i] != nullptr) p1_vis_[i]->adj_ += p1_loc.adj();
              } else {
                p1_scalar_adj += p1_loc.adj();
              }
            }
          }
          if (from_nuisance_) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            block->gradient[saved_pos_ + static_cast<size_t>(i)] += u_loc.adj();
#endif
          } else if (in_vars_ != nullptr) {
            in_vars_[i].vi_->adj_ += u_loc.adj();
          } else {
            in_vis_[i]->adj_ += u_loc.adj();
          }
        }
      };
      ::nico::auto_chunking::for_each_chunk(m_, run_chunk);
      if constexpr (P0IsVar && !P0IsVec) {
        if (p0_vis_ != nullptr && p0_vis_[0] != nullptr) p0_vis_[0]->adj_ += p0_scalar_adj;
      }
      if constexpr (P1IsVar && !P1IsVec) {
        if (p1_vis_ != nullptr && p1_vis_[0] != nullptr) p1_vis_[0]->adj_ += p1_scalar_adj;
      }
    }
  };

  template <bool Jacobian, typename Ret, typename B0, typename B1, typename LP, typename Fn>
  __attribute__((noinline)) inline bool nico_try_read_constrain_1d_mixed_bounds(
      LP& lp, const Eigen::Index m, const B0& b0, const B1& b1, const bool has_b1,
      Fn fn, std::decay_t<Ret>& out_ret) {
    if (m <= 0) return false;
    const size_t total = static_cast<size_t>(m);
    if (!nico_can_chunk_read_span(total, m)) return false;
    const size_t saved_pos = this->pos_r_;
    if (saved_pos + total > this->r_size_) return false;
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total > nuisance_size_) return false;
    const double* p0_vals = nullptr;
    const double* p1_vals = nullptr;
    stan::math::vari** p0_vis = nullptr;
    stan::math::vari** p1_vis = nullptr;
    if (!nico_stage_1d_bound(b0, m, p0_vals, p0_vis)) return false;
    if (has_b1) {
      if (!nico_stage_1d_bound(b1, m, p1_vals, p1_vis)) return false;
    }
    constexpr bool P0IsVec = !stan::is_stan_scalar<std::decay_t<B0>>::value;
    constexpr bool P0IsVar = !stan::is_constant<std::decay_t<B0>>::value;
    constexpr bool P1IsVec = !stan::is_stan_scalar<std::decay_t<B1>>::value;
    constexpr bool P1IsVar = !stan::is_constant<std::decay_t<B1>>::value;
    const stan::math::var* base_ptr
        = from_nuisance ? nullptr : &scalar_ptr_increment(total);
    if (from_nuisance) this->pos_r_ += total;
    stan::math::vari** out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
        static_cast<long>(total));
    double lp_total = 0.0;
    auto fwd_chunk = [&](const long first, const long count) {
      NICO_STANS_OWN_BODY
      for (long i = first; i < first + count; i++) {
        double u_d = 0.0;
        if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
          const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
          u_d = block->values[saved_pos + static_cast<size_t>(i)];
#endif
        } else {
          u_d = base_ptr[i].val();
        }
        const double p0_d = P0IsVec ? p0_vals[i] : (p0_vals != nullptr ? p0_vals[0] : 0.0);
        const double p1_d = P1IsVec ? p1_vals[i] : (p1_vals != nullptr ? p1_vals[0] : 0.0);
        double lp_loc = 0.0;
        const double out_d = fn(u_d, p0_d, p1_d, lp_loc);
        if constexpr (Jacobian) lp_total += lp_loc;
        out_vis[i] = new stan::math::vari(out_d, false);
      }
    };
    ::nico::auto_chunking::for_each_chunk(static_cast<long>(m), fwd_chunk);
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(
            static_cast<long>(total));
        for (size_t p = 0; p < total; p++) kept_in_vis[p] = base_ptr[p].vi_;
      }
    }
    stan::math::var* const out_vars = ::nico::auto_chunking::vars_kept_for_a_read(m);
    for (size_t e = 0; e < total; e++) out_vars[e] = stan::math::var(out_vis[e]);
    auto* vi = new nico_1d_mixed_bounds_constrain_vari<
        Jacobian, P0IsVec, P0IsVar, P1IsVec, P1IsVar, Fn>(
        lp_total, fn, static_cast<long>(m), from_nuisance, saved_pos,
        kept_in_vars, kept_in_vis, out_vis, p0_vals, p0_vis, p1_vals, p1_vis);
    if constexpr (Jacobian) lp += stan::math::var(vi);
    const std::uintptr_t op_out
        = ::nico::auto_chunking::hold_a_read_of_the_parameters(out_vars, m, 1);
    using R = std::decay_t<Ret>;
    if constexpr (std::is_same<R, vector_t>::value) {
      reinterpret_cast<nico_vst_t&>(out_ret).nico_hold(op_out, m);
    } else if constexpr (std::is_same<R, row_vector_t>::value) {
      using nico_rst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
      reinterpret_cast<nico_rst_t&>(out_ret).nico_hold(op_out, m);
    } else {
      out_ret = ::nico::auto_chunking::make_a_held_op_array(op_out, static_cast<long>(m));
    }
    return true;
  }

  template <bool Jacobian, typename Ret, typename LP, typename Fn>
  inline bool nico_try_read_constrain_matrix_array_bounds(
      LP& lp, const size_t vecsize, const Eigen::Index mat_rows,
      const Eigen::Index mat_cols, const Eigen::Index n_free,
      const double p0_val, stan::math::vari* p0_vi,
      const double p1_val, stan::math::vari* p1_vi,
      Fn fn, std::decay_t<Ret>& out_vec) {
    if (vecsize == 0 || mat_rows <= 0 || mat_cols <= 0 || n_free <= 0) {
      return false;
    }
    const long n_mats = static_cast<long>(vecsize);
    const size_t total_free = vecsize * static_cast<size_t>(n_free);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(n_mats))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total_free);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    const stan::math::var* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total_free;
    } else {
      base_ptr = &scalar_ptr_increment(total_free);
    }
    const long elems = static_cast<long>(mat_rows) * static_cast<long>(mat_cols);
    double* const vals = ::nico::auto_chunking::numbers_kept_for_a_read(n_mats * elems);
    double lp_total = 0.0;
    {
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(
          static_cast<long>(n_free));
      auto fwd_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
        for (long i = b; i < b + n; i++) {
          if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos
                                + static_cast<size_t>(i) * static_cast<size_t>(n_free);
            std::memcpy(u_buf, src, static_cast<size_t>(n_free) * sizeof(double));
#endif
          } else {
            const stan::math::var* src = base_ptr + i * static_cast<long>(n_free);
            for (Eigen::Index p = 0; p < n_free; p++) u_buf[p] = src[p].vi_->val_;
          }
          Eigen::Map<const dvec_t> u_map(u_buf, n_free);
          double lp_loc = 0.0;
          Eigen::Map<Eigen::Matrix<double, -1, -1>>(
              vals + i * elems, mat_rows, mat_cols) = fn(u_map, p0_val, p1_val, lp_loc);
          if constexpr (Jacobian) lp_total += lp_loc;
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats, fwd_chunk);
    }
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(n_mats), n_free);
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(n_mats), n_free);
    }

    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_free));
        for (size_t q = 0; q < total_free; q++) kept_in_vis[q] = base_ptr[q].vi_;
      }
    }
    stan::math::vari** const out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(n_mats) * static_cast<long>(elems));
    auto* cb_vari = new nico_matrix_array_bounds_constrain_vari<Jacobian, Fn>(
        lp_total, fn, n_mats, static_cast<long>(n_free),
        static_cast<long>(mat_rows), static_cast<long>(mat_cols),
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_val, p0_vi, p1_val, p1_vi);
    {
      NICO_STANS_OWN_BODY
      out_vec.resize(vecsize);
      for (long i = 0; i < n_mats; i++) {
        const double* src = vals + i * elems;
        stan::math::vari** vdst = out_vis + i * elems;
        for (long e = 0; e < elems; e++) {
          vdst[e] = new stan::math::vari(
              src[e],
              false);
        }
        nico_populate_var_matrix_from_vis(
            out_vec[static_cast<std::size_t>(i)],
            vdst,
            mat_rows,
            mat_cols);
      }
    }
    if constexpr (Jacobian) lp += stan::math::var(cb_vari);
    return true;
  }

  template <bool Jacobian, typename Ret, typename LP, typename Fn>
  inline bool nico_try_read_constrain_3d_array_bounds(
      LP& lp, const size_t vecsize, const Eigen::Index dim1,
      const Eigen::Index dim2,
      const double p0_val, stan::math::vari* p0_vi,
      const double p1_val, stan::math::vari* p1_vi,
      Fn fn, std::decay_t<Ret>& out_vec) {
    using MidT = std::decay_t<value_type_t<Ret>>;
    using InnerT = std::decay_t<value_type_t<MidT>>;
    if (vecsize == 0 || dim1 <= 0 || dim2 <= 0) {
      return false;
    }
    const long elems = static_cast<long>(dim1) * static_cast<long>(dim2);
    const long n_mats = static_cast<long>(vecsize);
    const size_t total_free = vecsize * static_cast<size_t>(elems);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(n_mats))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total_free);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    const stan::math::var* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total_free;
    } else {
      base_ptr = &scalar_ptr_increment(total_free);
    }
    double* const vals = ::nico::auto_chunking::numbers_kept_for_a_read(n_mats * elems);
    double lp_total = 0.0;
    {
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(
          static_cast<long>(elems));
      auto fwd_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
        for (long i = b; i < b + n; i++) {
          if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos
                                + static_cast<size_t>(i) * static_cast<size_t>(elems);
            std::memcpy(u_buf, src, static_cast<size_t>(elems) * sizeof(double));
#endif
          } else {
            const stan::math::var* src = base_ptr + i * elems;
            for (long p = 0; p < elems; p++) u_buf[p] = src[p].vi_->val_;
          }
          Eigen::Map<const dvec_t> u_map(u_buf, elems);
          double lp_loc = 0.0;
          Eigen::Map<Eigen::Matrix<double, -1, -1>>(vals + i * elems, elems, 1)
              = fn(u_map, p0_val, p1_val, lp_loc);
          if constexpr (Jacobian) lp_total += lp_loc;
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats, fwd_chunk);
    }
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(n_mats), static_cast<Eigen::Index>(elems));
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(n_mats), static_cast<Eigen::Index>(elems));
    }
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_free));
        for (size_t q = 0; q < total_free; q++) kept_in_vis[q] = base_ptr[q].vi_;
      }
    }
    stan::math::vari** const out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(n_mats) * static_cast<long>(elems));
    auto* cb_vari = new nico_matrix_array_bounds_constrain_vari<Jacobian, Fn>(
        lp_total, fn, n_mats, elems, elems, 1,
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_val, p0_vi, p1_val, p1_vi);
    {
      NICO_STANS_OWN_BODY
      out_vec.resize(vecsize);
      for (long i = 0; i < n_mats; i++) {
        auto& mid = out_vec[static_cast<std::size_t>(i)];
        mid.resize(static_cast<std::size_t>(dim1));
        const double* src = vals + i * elems;
        stan::math::vari** vdst = out_vis + i * elems;
        for (Eigen::Index j = 0; j < dim1; j++) {
          const long base_e = static_cast<long>(j) * static_cast<long>(dim2);
          for (Eigen::Index k = 0; k < dim2; k++) {
            const long e = base_e + static_cast<long>(k);
            vdst[e] = new stan::math::vari(
                src[e],
                false);
          }
          nico_populate_var_1d_from_vis(
              mid[static_cast<std::size_t>(j)],
              vdst + base_e,
              dim2);
        }
      }
    }
    if constexpr (Jacobian) lp += stan::math::var(cb_vari);
    return true;
  }

  template <bool Jacobian, typename Ret, typename LP, typename Fn>
  inline bool nico_try_read_constrain_4d_array_bounds(
      LP& lp, const size_t vecsize, const Eigen::Index dim1,
      const Eigen::Index dim2, const Eigen::Index dim3,
      const double p0_val, stan::math::vari* p0_vi,
      const double p1_val, stan::math::vari* p1_vi,
      Fn fn, std::decay_t<Ret>& out_vec) {
    using Mid1T = std::decay_t<value_type_t<Ret>>;
    using Mid2T = std::decay_t<value_type_t<Mid1T>>;
    using InnerT = std::decay_t<value_type_t<Mid2T>>;
    if (vecsize == 0 || dim1 <= 0 || dim2 <= 0 || dim3 <= 0) {
      return false;
    }
    const long elems = static_cast<long>(dim1) * static_cast<long>(dim2) * static_cast<long>(dim3);
    const long n_mats = static_cast<long>(vecsize);
    const size_t total_free = vecsize * static_cast<size_t>(elems);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(n_mats))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total_free);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    const stan::math::var* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total_free;
    } else {
      base_ptr = &scalar_ptr_increment(total_free);
    }
    double* const vals = ::nico::auto_chunking::numbers_kept_for_a_read(n_mats * elems);
    double lp_total = 0.0;
    {
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(
          static_cast<long>(elems));
      auto fwd_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
        for (long i = b; i < b + n; i++) {
          if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos
                                + static_cast<size_t>(i) * static_cast<size_t>(elems);
            std::memcpy(u_buf, src, static_cast<size_t>(elems) * sizeof(double));
#endif
          } else {
            const stan::math::var* src = base_ptr + i * elems;
            for (long p = 0; p < elems; p++) u_buf[p] = src[p].vi_->val_;
          }
          Eigen::Map<const dvec_t> u_map(u_buf, elems);
          double lp_loc = 0.0;
          Eigen::Map<Eigen::Matrix<double, -1, -1>>(vals + i * elems, elems, 1)
              = fn(u_map, p0_val, p1_val, lp_loc);
          if constexpr (Jacobian) lp_total += lp_loc;
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats, fwd_chunk);
    }
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(n_mats), static_cast<Eigen::Index>(elems));
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(n_mats), static_cast<Eigen::Index>(elems));
    }
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_free));
        for (size_t q = 0; q < total_free; q++) kept_in_vis[q] = base_ptr[q].vi_;
      }
    }
    stan::math::vari** const out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(n_mats) * static_cast<long>(elems));
    auto* cb_vari = new nico_matrix_array_bounds_constrain_vari<Jacobian, Fn>(
        lp_total, fn, n_mats, elems, elems, 1,
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_val, p0_vi, p1_val, p1_vi);
    {
      NICO_STANS_OWN_BODY
      out_vec.resize(vecsize);
      for (long i = 0; i < n_mats; i++) {
        auto& mid1 = out_vec[static_cast<std::size_t>(i)];
        mid1.resize(static_cast<std::size_t>(dim1));
        const double* src = vals + i * elems;
        stan::math::vari** vdst = out_vis + i * elems;
        for (Eigen::Index j = 0; j < dim1; j++) {
          auto& mid2 = mid1[static_cast<std::size_t>(j)];
          mid2.resize(static_cast<std::size_t>(dim2));
          for (Eigen::Index k = 0; k < dim2; k++) {
            const long base_e = (static_cast<long>(j) * static_cast<long>(dim2) + static_cast<long>(k))
                                * static_cast<long>(dim3);
            for (Eigen::Index l = 0; l < dim3; l++) {
              const long e = base_e + static_cast<long>(l);
              vdst[e] = new stan::math::vari(
                  src[e],
                  false);
            }
            nico_populate_var_1d_from_vis(
                mid2[static_cast<std::size_t>(k)],
                vdst + base_e,
                dim3);
          }
        }
      }
    }
    if constexpr (Jacobian) lp += stan::math::var(cb_vari);
    return true;
  }

  template <bool Jacobian, typename Ret, typename LP, typename Fn>
  inline bool nico_try_read_constrain_nested2d_array(
      LP& lp, const size_t outer_n, const size_t inner_m,
      const Eigen::Index out_rows, const Eigen::Index out_cols,
      const Eigen::Index n_free, Fn fn, std::decay_t<Ret>& out_vec) {
    using MidT = std::decay_t<value_type_t<Ret>>;
    using ElemT = std::decay_t<value_type_t<MidT>>;
    if (outer_n == 0 || inner_m == 0 || out_rows <= 0 || out_cols <= 0
        || n_free <= 0) {
      return false;
    }
    const size_t total_items_sz = outer_n * inner_m;
    const long n_items = static_cast<long>(total_items_sz);
    const size_t total_free = total_items_sz * static_cast<size_t>(n_free);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(n_items))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total_free);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    const stan::math::var* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total_free;
    } else {
      base_ptr = &scalar_ptr_increment(total_free);
    }
    const long elems = static_cast<long>(out_rows) * static_cast<long>(out_cols);
    double* const vals = ::nico::auto_chunking::numbers_kept_for_a_read(n_items * elems);
    double lp_total = 0.0;
    {
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(
          static_cast<long>(n_free));
      auto fwd_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
        for (long i = b; i < b + n; i++) {
          if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos
                                + static_cast<size_t>(i) * static_cast<size_t>(n_free);
            std::memcpy(u_buf, src, static_cast<size_t>(n_free) * sizeof(double));
#endif
          } else {
            const stan::math::var* src = base_ptr + i * static_cast<long>(n_free);
            for (Eigen::Index p = 0; p < n_free; p++) u_buf[p] = src[p].vi_->val_;
          }
          Eigen::Map<const dvec_t> u_map(u_buf, n_free);
          double lp_loc = 0.0;
          Eigen::Map<Eigen::Matrix<double, -1, -1>>(
              vals + i * elems, out_rows, out_cols) = fn(u_map, lp_loc);
          if constexpr (Jacobian) lp_total += lp_loc;
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_items, fwd_chunk);
    }
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(n_items), n_free);
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(n_items), n_free);
    }
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_free));
        for (size_t q = 0; q < total_free; q++) kept_in_vis[q] = base_ptr[q].vi_;
      }
    }
    stan::math::vari** const out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_items_sz) * static_cast<long>(elems));
    auto* cb_vari = new nico_matrix_array_constrain_vari<Jacobian, Fn>(
        lp_total, fn, n_items, static_cast<long>(n_free),
        static_cast<long>(out_rows), static_cast<long>(out_cols),
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis);
    {
      NICO_STANS_OWN_BODY
      out_vec.resize(outer_n);
      for (std::size_t i = 0; i < outer_n; i++) {
        auto& mid = out_vec[i];
        mid.resize(inner_m);
        for (std::size_t m = 0; m < inner_m; m++) {
          const long idx = static_cast<long>(i * inner_m + m);
          const double* src = vals + idx * elems;
          stan::math::vari** vdst = out_vis + idx * elems;
          for (long e = 0; e < elems; e++) {
            vdst[e] = new stan::math::vari(
                src[e],
                false);
          }
          if constexpr (std::is_same<ElemT, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            nico_populate_var_matrix_from_vis(
                mid[m],
                vdst,
                out_rows,
                out_cols);
          } else {
            nico_populate_var_1d_from_vis(
                mid[m],
                vdst,
                out_rows);
          }
        }
      }
    }
    if constexpr (Jacobian) lp += stan::math::var(cb_vari);
    return true;
  }

  template <bool Jacobian, typename Ret, typename LP, typename Fn>
  inline bool nico_try_read_constrain_nested2d_mat_bounds(
      LP& lp, const size_t outer_n, const size_t inner_m,
      const Eigen::Index mat_rows, const Eigen::Index mat_cols,
      const double p0_val, stan::math::vari* p0_vi,
      const double p1_val, stan::math::vari* p1_vi,
      Fn fn, std::decay_t<Ret>& out_vec) {
    if (outer_n == 0 || inner_m == 0 || mat_rows <= 0 || mat_cols <= 0) {
      return false;
    }
    const size_t total_items_sz = outer_n * inner_m;
    const long n_items = static_cast<long>(total_items_sz);
    const long elems = static_cast<long>(mat_rows) * static_cast<long>(mat_cols);
    const size_t total_free = total_items_sz * static_cast<size_t>(elems);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(n_items))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total_free);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    const stan::math::var* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total_free;
    } else {
      base_ptr = &scalar_ptr_increment(total_free);
    }
    double* const vals = ::nico::auto_chunking::numbers_kept_for_a_read(n_items * elems);
    double lp_total = 0.0;
    {
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(
          static_cast<long>(elems));
      auto fwd_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
        for (long i = b; i < b + n; i++) {
          if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos
                                + static_cast<size_t>(i) * static_cast<size_t>(elems);
            std::memcpy(u_buf, src, static_cast<size_t>(elems) * sizeof(double));
#endif
          } else {
            const stan::math::var* src = base_ptr + i * elems;
            for (long p = 0; p < elems; p++) u_buf[p] = src[p].vi_->val_;
          }
          Eigen::Map<const dvec_t> u_map(u_buf, elems);
          double lp_loc = 0.0;
          Eigen::Map<Eigen::Matrix<double, -1, -1>>(
              vals + i * elems, mat_rows, mat_cols) = fn(u_map, p0_val, p1_val, lp_loc);
          if constexpr (Jacobian) lp_total += lp_loc;
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_items, fwd_chunk);
    }
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(n_items), static_cast<Eigen::Index>(elems));
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(n_items), static_cast<Eigen::Index>(elems));
    }
    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_free));
        for (size_t q = 0; q < total_free; q++) kept_in_vis[q] = base_ptr[q].vi_;
      }
    }
    stan::math::vari** const out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_items_sz) * static_cast<long>(elems));
    auto* cb_vari = new nico_matrix_array_bounds_constrain_vari<Jacobian, Fn>(
        lp_total, fn, n_items, elems,
        static_cast<long>(mat_rows), static_cast<long>(mat_cols),
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis,
        p0_val, p0_vi, p1_val, p1_vi);
    {
      NICO_STANS_OWN_BODY
      out_vec.resize(outer_n);
      for (std::size_t i = 0; i < outer_n; i++) {
        auto& mid = out_vec[i];
        mid.resize(inner_m);
        for (std::size_t m = 0; m < inner_m; m++) {
          const long idx = static_cast<long>(i * inner_m + m);
          const double* src = vals + idx * elems;
          stan::math::vari** vdst = out_vis + idx * elems;
          for (long e = 0; e < elems; e++) {
            vdst[e] = new stan::math::vari(
                src[e],
                false);
          }
          nico_populate_var_matrix_from_vis(
              mid[m],
              vdst,
              mat_rows,
              mat_cols);
        }
      }
    }
    if constexpr (Jacobian) lp += stan::math::var(cb_vari);
    return true;
  }

  template <bool Jacobian, typename Ret, typename LP, typename Fn>
  inline bool nico_try_read_constrain_matrix_array(
      LP& lp, const size_t vecsize, const Eigen::Index mat_rows,
      const Eigen::Index mat_cols, const Eigen::Index n_free, Fn fn,
      std::decay_t<Ret>& out_vec) {
    if (vecsize == 0 || mat_rows <= 0 || mat_cols <= 0 || n_free <= 0) {
      return false;
    }
    const long n_mats = static_cast<long>(vecsize);
    const size_t total_free = vecsize * static_cast<size_t>(n_free);
    if (!nico_can_chunk_read_span(total_free, static_cast<Eigen::Index>(n_mats))) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total_free);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + total_free > nuisance_size_) {
      return false;
    }
    const stan::math::var* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total_free;
    } else {
      base_ptr = &scalar_ptr_increment(total_free);
    }
    const long elems = static_cast<long>(mat_rows) * static_cast<long>(mat_cols);
    double* const vals = ::nico::auto_chunking::numbers_kept_for_a_read(n_mats * elems);
    double lp_total = 0.0;
    {
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      double* const u_buf = ::nico::auto_chunking::numbers_kept_for_a_read(
          static_cast<long>(n_free));
      auto fwd_chunk = [&](const long b, const long n) {
        NICO_STANS_OWN_BODY
        for (long i = b; i < b + n; i++) {
          if (from_nuisance) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain_if_any();
            const double* src = block->values + saved_pos
                                + static_cast<size_t>(i) * static_cast<size_t>(n_free);
            std::memcpy(u_buf, src, static_cast<size_t>(n_free) * sizeof(double));
#endif
          } else {
            const stan::math::var* src = base_ptr + i * static_cast<long>(n_free);
            for (Eigen::Index p = 0; p < n_free; p++) u_buf[p] = src[p].vi_->val_;
          }
          Eigen::Map<const dvec_t> u_map(u_buf, n_free);
          double lp_loc = 0.0;
          Eigen::Map<Eigen::Matrix<double, -1, -1>>(
              vals + i * elems, mat_rows, mat_cols) = fn(u_map, lp_loc);
          if constexpr (Jacobian) lp_total += lp_loc;
        }
      };
      ::nico::auto_chunking::for_each_chunk(n_mats, fwd_chunk);
    }
    if (from_nuisance) {
      (void)::nico::auto_chunking::hold_a_strided_nuisance_column(
          saved_pos, static_cast<Eigen::Index>(n_mats), n_free);
    } else {
      (void)::nico::auto_chunking::hold_a_read_of_the_parameters(
          base_ptr, static_cast<Eigen::Index>(n_mats), n_free);
    }

    const stan::math::var* kept_in_vars = nullptr;
    stan::math::vari** kept_in_vis = nullptr;
    if (!from_nuisance) {
      if (::nico::auto_chunking::vars_are_deserializer_parameters(
              base_ptr, static_cast<long>(total_free))) {
        kept_in_vars = base_ptr;
      } else {
        kept_in_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(total_free));
        for (size_t q = 0; q < total_free; q++) kept_in_vis[q] = base_ptr[q].vi_;
      }
    }
    stan::math::vari** const out_vis = ::nico::auto_chunking::pointers_kept_for_a_read<stan::math::vari*>(static_cast<long>(n_mats) * static_cast<long>(elems));
    auto* cb_vari = new nico_matrix_array_constrain_vari<Jacobian, Fn>(
        lp_total, fn, n_mats, static_cast<long>(n_free),
        static_cast<long>(mat_rows), static_cast<long>(mat_cols),
        from_nuisance, saved_pos, kept_in_vars, kept_in_vis, out_vis);
    {
      NICO_STANS_OWN_BODY
      out_vec.resize(vecsize);
      for (long i = 0; i < n_mats; i++) {
        const double* src = vals + i * elems;
        stan::math::vari** vdst = out_vis + i * elems;
        for (long e = 0; e < elems; e++) {
          vdst[e] = new stan::math::vari(
              src[e],
              false);
        }
        nico_populate_var_matrix_from_vis(
            out_vec[static_cast<std::size_t>(i)],
            vdst,
            mat_rows,
            mat_cols);
      }
    }
    if constexpr (Jacobian) lp += stan::math::var(cb_vari);
    return true;
  }
#endif
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_cholesky_factor_cov(LP& lp, const size_t vecsize,
                                                 Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const Eigen::Index M = static_cast<Eigen::Index>(std::get<0>(dims));
      const Eigen::Index N_c = static_cast<Eigen::Index>(std::get<1>(dims));
      if (M >= N_c && N_c >= 1) {
        const Eigen::Index n_free = (N_c * (N_c + 1)) / 2 + (M - N_c) * N_c;
        std::decay_t<Ret> ret_fast;
        auto fn = [M, N_c](const auto& u, auto& lp_loc) {
          return stan::math::cholesky_factor_constrain<Jacobian>(u, M, N_c, lp_loc);
        };
        if (nico_try_read_constrain_matrix_array<Jacobian, Ret>(
                lp, vecsize, M, N_c, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<matrix_t>>::value
                  && sizeof...(Sizes) == 3) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index M = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index N = static_cast<Eigen::Index>(std::get<2>(dims));
      if (M >= N && N >= 1) {
        const Eigen::Index n_free = (N * (N + 1)) / 2 + (M - N) * N;
        std::decay_t<Ret> ret_fast;
        auto fn = [M, N](const auto& u, auto& lp_loc) {
          return stan::math::cholesky_factor_constrain<Jacobian>(u, M, N, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, M, N, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cholesky_factor_constrain of an array",
                                                                   static_cast<long>(vecsize)
                                                                       * static_cast<long>(nico_total_elems(sizes...)));
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_cholesky_factor_cov<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next Cholesky factor for a correlation matrix with
   * the specified dimensionality, reading from an unconstrained
   * vector of the appropriate size, and increment the log
   * probability reference with the log Jacobian adjustment for
   * the transform.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @param lp Log probability reference to increment.
   * @param K Rows and columns of Cholesky factor
   * @return Next Cholesky factor for a correlation matrix.
   * @throw std::domain_error if the matrix is not a valid
   *    Cholesky factor for a correlation matrix.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  template <bool Jacobian, typename LP>
  __attribute__((noinline)) inline bool nico_try_read_cholesky_factor_corr(
      LP& lp, const Eigen::Index K, matrix_t& out) {
    if (K < 2) return false;
    const Eigen::Index k_choose_2 = (K * (K - 1)) / 2;
    if (!nico_can_chunk_read_span(static_cast<size_t>(k_choose_2), k_choose_2)) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(static_cast<size_t>(k_choose_2));
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + static_cast<size_t>(k_choose_2) > nuisance_size_) {
      return false;
    }
    const auto* base_ptr = from_nuisance ? nullptr : &scalar_ptr_increment(static_cast<size_t>(k_choose_2));
    if (from_nuisance) this->pos_r_ += static_cast<size_t>(k_choose_2);
    auto read_z = [&](const Eigen::Index idx) -> stan::math::var {
      const stan::math::var raw_y = from_nuisance
          ? stan::math::var(::nico::auto_chunking::nuisance_value(saved_pos + static_cast<size_t>(idx)))
          : base_ptr[idx];
      return stan::math::tanh(raw_y);
    };
    stan::math::var lp_delta(0.0);
    if constexpr (Jacobian) {
      vector_t y;
      if (from_nuisance) {
        y = nico_flat_nuisance_read(saved_pos, k_choose_2);
      } else {
        ::nico::auto_chunking::view_of_the_parameters(y, base_ptr, k_choose_2);
      }
      const vector_t z = stan::math::tanh(y);
      lp_delta += stan::math::sum(stan::math::log1m(stan::math::square(z)));
    }
    if constexpr (!Jacobian) {
      vector_t y_all;
      if (from_nuisance) {
        y_all = nico_flat_nuisance_read(saved_pos, k_choose_2);
      } else {
        ::nico::auto_chunking::view_of_the_parameters(y_all, base_ptr, k_choose_2);
      }
      (void)y_all;
    }
    if (::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
      auto& sout = reinterpret_cast<nico_mst_t&>(out);
      sout.nico_wait_in_rows(K, K);
      Eigen::Index pos = 0;
      for (Eigen::Index i = 0; i < K; i++) {
        vector_t row_v;
        reinterpret_cast<nico_vst_t&>(row_v).nico_wait(K);
        long op_k = -1;
        auto* ov = ::nico::auto_chunking::acquire_written_overlay(row_v, op_k);
        if (i == 0) {
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, 0L, 1.0);
        } else {
          const stan::math::var x_i0 = read_z(pos++);
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, 0L, x_i0);
          stan::math::var sum_sqs = stan::math::square(x_i0);
          for (Eigen::Index j = 1; j < i; j++) {
            if constexpr (Jacobian) lp_delta += 0.5 * stan::math::log1m(sum_sqs);
            const stan::math::var z_k = read_z(pos++);
            const stan::math::var x_ij = z_k * stan::math::sqrt(1.0 - sum_sqs);
            ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(j), x_ij);
            sum_sqs += stan::math::square(x_ij);
          }
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(i), stan::math::sqrt(1.0 - sum_sqs));
        }
        for (Eigen::Index c = i + 1; c < K; c++) {
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(c), 0.0);
        }
        const std::uintptr_t op_r = static_cast<std::uintptr_t>(op_k + 1);
        ::nico::auto_chunking::operation_is_shared(op_r);
        sout.nico_hold_the_row(i, op_r);
      }
      if constexpr (Jacobian) lp += lp_delta;
      return true;
    }
    out.resize(K, K);
    out.setZero();
    out.coeffRef(0, 0) = 1.0;
    Eigen::Index pos = 0;
    for (Eigen::Index i = 1; i < K; i++) {
      out.coeffRef(i, 0) = read_z(pos++);
      stan::math::var sum_sqs = stan::math::square(out.coeff(i, 0));
      for (Eigen::Index j = 1; j < i; j++) {
        if constexpr (Jacobian) lp_delta += 0.5 * stan::math::log1m(sum_sqs);
        const stan::math::var z_k = read_z(pos++);
        out.coeffRef(i, j) = z_k * stan::math::sqrt(1.0 - sum_sqs);
        sum_sqs += stan::math::square(out.coeff(i, j));
      }
      out.coeffRef(i, i) = stan::math::sqrt(1.0 - sum_sqs);
    }
    if constexpr (Jacobian) lp += lp_delta;
    return true;
  }
#endif
  template <typename Ret, bool Jacobian, typename LP,
            require_matrix_t<Ret>* = nullptr>
  inline auto read_constrain_cholesky_factor_corr(LP& lp, Eigen::Index K) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      //// (Stan's cholesky_corr_constrain run chunk by chunk, functions/cholesky_corr_constrain.hpp, when its free
      ////  values are read by chunks)
      if (K >= 2) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>((K * (K - 1)) / 2);
        if (::nico::chunked_functions::cholesky_corr_runs_by_chunks(y, K)) {
          matrix_t x_held;
          ::nico::chunked_functions::cholesky_corr_constrain_by_chunks<Jacobian>(y, K, &lp, x_held);
          return x_held;
        }
        this->pos_r_ = saved_pos;
      }
      matrix_t out;
      if (nico_try_read_cholesky_factor_corr<Jacobian>(lp, K, out)) {
        return out;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::cholesky_corr_constrain<Jacobian>(
        this->read<conditional_var_val_t<Ret, vector_t>>((K * (K - 1)) / 2), K,
        lp);
  }

  /**
   * Return the next Cholesky factor for a correlation matrix with
   * the specified dimensionality, reading from an unconstrained
   * vector of the appropriate size, and increment the log
   * probability reference with the log Jacobian adjustment for
   * the transform.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Next Cholesky factor for a correlation matrix.
   * @throw std::domain_error if the matrix is not a valid
   *    Cholesky factor for a correlation matrix.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_cholesky_factor_corr(LP& lp, const size_t vecsize,
                                                  Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index K = static_cast<Eigen::Index>((sizes, ...));
      if (K >= 2) {
        const Eigen::Index n_free = (K * (K - 1)) / 2;
        std::decay_t<Ret> ret_fast;
        auto fn = [K](const auto& u, auto& lp_loc) {
          return stan::math::cholesky_corr_constrain<Jacobian>(u, K, lp_loc);
        };
        if (nico_try_read_constrain_matrix_array<Jacobian, Ret>(
                lp, vecsize, K, K, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<matrix_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index K = static_cast<Eigen::Index>(std::get<1>(dims));
      if (K >= 2) {
        const Eigen::Index n_free = (K * (K - 1)) / 2;
        std::decay_t<Ret> ret_fast;
        auto fn = [K](const auto& u, auto& lp_loc) {
          return stan::math::cholesky_corr_constrain<Jacobian>(u, K, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, K, K, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces of K x K makes every element of it
    ////  during sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      const long K = static_cast<long>(std::get<sizeof...(Sizes) - 1>(std::make_tuple(sizes...)));
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cholesky_corr_constrain of an array",
                                                                   static_cast<long>(vecsize)
                                                                       * static_cast<long>(nico_total_elems(sizes...)) * K);
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_cholesky_factor_corr<value_type_t<Ret>,
                                                    Jacobian>(lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next covariance matrix of the specified dimensionality,
   * incrementing the specified reference with the log absolute Jacobian
   * determinant.
   *
   * <p>See <code>stan::math::cov_matrix_constrain(Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * @param k Dimensionality of the (square) covariance matrix.
   * @return The next covariance matrix of the specified dimensionality.
   */
  template <typename Ret, bool Jacobian, typename LP,
            require_matrix_t<Ret>* = nullptr>
  inline auto read_constrain_cov_matrix(LP& lp, Eigen::Index k) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      //// (Stan's cov_matrix_constrain run chunk by chunk, functions/cov_matrix_constrain.hpp, when its free values are
      ////  read by chunks)
      if (k >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(k + (k * (k - 1)) / 2);
        if (::nico::chunked_functions::cov_matrix_runs_by_chunks(y, k)) {
          matrix_t x_held;
          ::nico::chunked_functions::cov_matrix_constrain_by_chunks<Jacobian>(y, k, &lp, x_held);
          return x_held;
        }
        this->pos_r_ = saved_pos;
      }
      matrix_t out;
      if (nico_try_read_cholesky_cov_square<Jacobian, true>(lp, k, out)) {
        return out;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::cov_matrix_constrain<Jacobian>(
        this->read<conditional_var_val_t<Ret, vector_t>>(k + (k * (k - 1)) / 2),
        k, lp);
  }

  /**
   * Return the next covariance matrix of the specified dimensionality,
   * incrementing the specified reference with the log absolute Jacobian
   * determinant.
   *
   * <p>See <code>stan::math::cov_matrix_constrain(Matrix,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return The next covariance matrix of the specified dimensionality.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  auto read_constrain_cov_matrix(LP& lp, const size_t vecsize, Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k = static_cast<Eigen::Index>((sizes, ...));
      if (k >= 2) {
        const Eigen::Index n_free = k + (k * (k - 1)) / 2;
        std::decay_t<Ret> ret_fast;
        auto fn = [k](const auto& u, auto& lp_loc) {
          return stan::math::cov_matrix_constrain<Jacobian>(u, k, lp_loc);
        };
        if (nico_try_read_constrain_matrix_array<Jacobian, Ret>(
                lp, vecsize, k, k, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<matrix_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index K = static_cast<Eigen::Index>(std::get<1>(dims));
      if (K >= 1) {
        const Eigen::Index n_free = (K * (K + 1)) / 2;
        std::decay_t<Ret> ret_fast;
        auto fn = [K](const auto& u, auto& lp_loc) {
          return stan::math::cov_matrix_constrain<Jacobian>(u, K, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, K, K, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces of K x K makes every element of it
    ////  during sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      const long K = static_cast<long>(std::get<sizeof...(Sizes) - 1>(std::make_tuple(sizes...)));
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cov_matrix_constrain of an array",
                                                                   static_cast<long>(vecsize)
                                                                       * static_cast<long>(nico_total_elems(sizes...)) * K);
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_cov_matrix<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next object transformed to be a (partial)
   * correlation between -1 and 1, incrementing the specified
   * reference with the log of the absolute Jacobian determinant.
   *
   * <p>See <code>stan::math::corr_constrain(T,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param k Dimensions of matrix return type.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  template <bool Jacobian, typename LP>
  __attribute__((noinline)) inline bool nico_try_read_corr_matrix(
      LP& lp, const Eigen::Index K, matrix_t& out) {
    if (K < 2) return false;
    const Eigen::Index k_choose_2 = (K * (K - 1)) / 2;
    if (!nico_can_chunk_read_span(static_cast<size_t>(k_choose_2), k_choose_2)) {
      return false;
    }
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(static_cast<size_t>(k_choose_2));
    const bool from_nuisance = (saved_pos < nuisance_size_);
    if (from_nuisance && saved_pos + static_cast<size_t>(k_choose_2) > nuisance_size_) {
      return false;
    }
    const auto* base_ptr = from_nuisance ? nullptr : &scalar_ptr_increment(static_cast<size_t>(k_choose_2));
    if (from_nuisance) this->pos_r_ += static_cast<size_t>(k_choose_2);
    const bool use_held_K = ::nico::auto_chunking::rows_are_cut(static_cast<long>(K));
    if constexpr (!Jacobian) {
      vector_t y_all;
      if (from_nuisance) {
        y_all = nico_flat_nuisance_read(saved_pos, k_choose_2);
      } else {
        ::nico::auto_chunking::view_of_the_parameters(y_all, base_ptr, k_choose_2);
      }
      (void)y_all;
    }
    stan::math::var lp_delta(0.0);
    if constexpr (Jacobian) {
      vector_t y;
      if (from_nuisance) {
        y = nico_flat_nuisance_read(saved_pos, k_choose_2);
      } else {
        ::nico::auto_chunking::view_of_the_parameters(y, base_ptr, k_choose_2);
      }
      const vector_t z = stan::math::tanh(y);
      const vector_t log1m_sq = stan::math::log1m(stan::math::square(z));
      lp_delta += stan::math::sum(log1m_sq);
      Eigen::Index jpos = 0;
      stan::math::var jac_acc(0.0);
      for (Eigen::Index k = 1; k <= K - 2; k++) {
        const Eigen::Index pull = K - k;
        const vector_t& seg = ::nico::auto_chunking::range_of_a_vector(log1m_sq, jpos, pull, 1);
        jac_acc += static_cast<double>(K - k - 1) * stan::math::sum(seg);
        jpos += pull;
      }
      lp_delta += 0.5 * jac_acc;
    }
    auto read_z = [&](const Eigen::Index idx) -> stan::math::var {
      const stan::math::var raw_y = from_nuisance
          ? stan::math::var(::nico::auto_chunking::nuisance_value(saved_pos + static_cast<size_t>(idx)))
          : base_ptr[idx];
      return stan::math::tanh(raw_y);
    };
    if (use_held_K) {
      matrix_t L;
      auto& sout = reinterpret_cast<nico_mst_t&>(L);
      sout.nico_wait(K, K);
      stan::math::var* acc = ::nico::auto_chunking::vars_kept_for_a_read(K);
      Eigen::Index pos = 0;
      Eigen::Index pull = K - 1;
      {
        vector_t col_v;
        reinterpret_cast<nico_vst_t&>(col_v).nico_wait(K);
        long op_k = -1;
        auto* ov = ::nico::auto_chunking::acquire_written_overlay(col_v, op_k);
        ::nico::auto_chunking::written_overlay_set_scalar(*ov, 0L, 1.0);
        for (Eigen::Index m = 1; m < K; m++) {
          const stan::math::var t = read_z(m - 1);
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(m), t);
          new (&acc[m]) stan::math::var(1.0 - t * t);
        }
        const std::uintptr_t op_c = static_cast<std::uintptr_t>(op_k + 1);
        ::nico::auto_chunking::operation_is_shared(op_c);
        sout.nico_hold_the_column(0, op_c);
      }
      for (Eigen::Index i = 1; i < K - 1; i++) {
        pos += pull;
        --pull;
        vector_t col_v;
        reinterpret_cast<nico_vst_t&>(col_v).nico_wait(K);
        long op_k = -1;
        auto* ov = ::nico::auto_chunking::acquire_written_overlay(col_v, op_k);
        for (Eigen::Index r = 0; r < i; r++) {
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(r), 0.0);
        }
        ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(i), stan::math::sqrt(acc[i]));
        for (Eigen::Index r = 0; r < pull; r++) {
          const Eigen::Index m = i + 1 + r;
          const stan::math::var t = read_z(pos + r);
          const stan::math::var a = acc[m];
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(m), t * stan::math::sqrt(a));
          acc[m] = a * (1.0 - t * t);
        }
        const std::uintptr_t op_c = static_cast<std::uintptr_t>(op_k + 1);
        ::nico::auto_chunking::operation_is_shared(op_c);
        sout.nico_hold_the_column(i, op_c);
      }
      {
        vector_t col_v;
        reinterpret_cast<nico_vst_t&>(col_v).nico_wait(K);
        long op_k = -1;
        auto* ov = ::nico::auto_chunking::acquire_written_overlay(col_v, op_k);
        for (Eigen::Index r = 0; r < K - 1; r++) {
          ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(r), 0.0);
        }
        ::nico::auto_chunking::written_overlay_set_scalar(*ov, static_cast<long>(K - 1), stan::math::sqrt(acc[K - 1]));
        const std::uintptr_t op_c = static_cast<std::uintptr_t>(op_k + 1);
        ::nico::auto_chunking::operation_is_shared(op_c);
        sout.nico_hold_the_column(K - 1, op_c);
      }
      if constexpr (Jacobian) lp += lp_delta;
      out = stan::math::multiply(L, stan::math::transpose(L));
      return true;
    }
    matrix_t L(K, K);
    L.setZero();
    Eigen::Index pos = 0;
    Eigen::Index pull = K - 1;
    L.coeffRef(0, 0) = stan::math::var(1.0);
    for (Eigen::Index m = 1; m < K; m++) {
      const stan::math::var t = read_z(m - 1);
      L.coeffRef(m, 0) = t;
      L.coeffRef(0, m) = 1.0 - t * t;
    }
    for (Eigen::Index i = 1; i < K - 1; i++) {
      pos += pull;
      --pull;
      L.coeffRef(i, i) = stan::math::sqrt(L.coeff(0, i));
      for (Eigen::Index r = 0; r < pull; r++) {
        const Eigen::Index m = i + 1 + r;
        const stan::math::var t = read_z(pos + r);
        const stan::math::var a = L.coeff(0, m);
        L.coeffRef(m, i) = t * stan::math::sqrt(a);
        L.coeffRef(0, m) = a * (1.0 - t * t);
      }
    }
    L.coeffRef(K - 1, K - 1) = stan::math::sqrt(L.coeff(0, K - 1));
    for (Eigen::Index m = 1; m < K; m++) {
      L.coeffRef(0, m) = stan::math::var(0.0);
    }
    if constexpr (Jacobian) lp += lp_delta;
    out = stan::math::multiply_lower_tri_self_transpose(L);
    return true;
  }
#endif
  template <typename Ret, bool Jacobian, typename LP,
            require_not_std_vector_t<Ret>* = nullptr,
            require_matrix_t<Ret>* = nullptr>
  inline auto read_constrain_corr_matrix(LP& lp, Eigen::Index k) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      //// (Stan's corr_matrix_constrain run chunk by chunk, functions/corr_matrix_constrain.hpp, when its free values
      ////  are read by chunks)
      if (k >= 2) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>((k * (k - 1)) / 2);
        if (::nico::chunked_functions::corr_matrix_runs_by_chunks(y, k)) {
          matrix_t x_held;
          ::nico::chunked_functions::corr_matrix_constrain_by_chunks<Jacobian>(y, k, &lp, x_held);
          return x_held;
        }
        this->pos_r_ = saved_pos;
      }
      matrix_t out;
      if (nico_try_read_corr_matrix<Jacobian>(lp, k, out)) {
        return out;
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::corr_matrix_constrain<Jacobian>(
        this->read<conditional_var_val_t<Ret, vector_t>>((k * (k - 1)) / 2), k,
        lp);
  }

  /**
   * Specialization of `read_corr` for `std::vector` return types.
   *
   * <p>See <code>stan::math::corr_constrain(T,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return The next scalar transformed to a correlation.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_corr_matrix(LP& lp, const size_t vecsize,
                                         Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                  && sizeof...(Sizes) == 1) {
      const Eigen::Index k = static_cast<Eigen::Index>((sizes, ...));
      if (k >= 2) {
        const Eigen::Index n_free = (k * (k - 1)) / 2;
        std::decay_t<Ret> ret_fast;
        auto fn = [k](const auto& u, auto& lp_loc) {
          return stan::math::corr_matrix_constrain<Jacobian>(u, k, lp_loc);
        };
        if (nico_try_read_constrain_matrix_array<Jacobian, Ret>(
                lp, vecsize, k, k, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<matrix_t>>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index K = static_cast<Eigen::Index>(std::get<1>(dims));
      if (K >= 2) {
        const Eigen::Index n_free = (K * (K - 1)) / 2;
        std::decay_t<Ret> ret_fast;
        auto fn = [K](const auto& u, auto& lp_loc) {
          return stan::math::corr_matrix_constrain<Jacobian>(u, K, lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, K, K, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces of K x K makes every element of it
    ////  during sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      const long K = static_cast<long>(std::get<sizeof...(Sizes) - 1>(std::make_tuple(sizes...)));
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_matrix_constrain of an array",
                                                                   static_cast<long>(vecsize)
                                                                       * static_cast<long>(nico_total_elems(sizes...)) * K);
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_corr_matrix<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next object transformed to a matrix with simplexes along the
   * columns
   *
   * <p>See <code>stan::math::stochastic_column_constrain(T,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param rows Rows of matrix
   * @param cols Cols of matrix
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  template <bool Jacobian>
  __attribute__((noinline)) inline vector_t nico_chunked_simplex_vec(
      const vector_t& y, stan::math::var& lp_acc) {
    const vector_t adj_y = ::nico::auto_chunking::simplex_shift_subtract_of(y);
    const vector_t log_z = stan::math::log_inv_logit(adj_y);
    const vector_t log1m_z = stan::math::log1m_inv_logit(adj_y);
    const vector_t log_stick_before = ::nico::auto_chunking::exclusive_cumulative_sum_of(log1m_z);
    const vector_t x_head = stan::math::exp(stan::math::add(log_z, log_stick_before));
    const stan::math::var x_last = stan::math::exp(stan::math::sum(log1m_z));
    vector_t x = stan::math::append_row(x_head, x_last);
    if constexpr (Jacobian) {
      lp_acc += stan::math::sum(
          stan::math::add(log_stick_before, stan::math::add(log_z, log1m_z)));
    }
    return x;
  }

  template <bool Jacobian, typename LP>
  __attribute__((noinline)) inline bool nico_try_read_stochastic_col_along_cut(
      LP& lp, const Eigen::Index rows, const Eigen::Index cols, matrix_t& out) {
    const Eigen::Index km1 = rows - 1;
    if (km1 < 2 || cols <= 0) return false;
    const size_t total = static_cast<size_t>(km1) * static_cast<size_t>(cols);
    if (!nico_can_chunk_read_span(total, km1)) return false;
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    const T* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total;
    } else {
      base_ptr = &scalar_ptr_increment(total);
    }
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    sout.nico_wait(rows, cols);
    stan::math::var lp_delta(0.0);
    bool ok = true;
    for (Eigen::Index j = 0; j < cols; j++) {
      vector_t y_j;
      const std::uintptr_t op_in = from_nuisance
          ? ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(
                saved_pos + static_cast<size_t>(j) * static_cast<size_t>(km1), km1)
          : ::nico::auto_chunking::hold_a_read_of_the_parameters(
                base_ptr + j * km1, km1, 1);
      ::nico::auto_chunking::operation_is_shared(op_in);
      reinterpret_cast<nico_vst_t&>(y_j).nico_hold(op_in, km1);
      vector_t x_j = nico_chunked_simplex_vec<Jacobian>(y_j, lp_delta);
      const auto& sx_j = reinterpret_cast<const nico_vst_t&>(x_j);
      if (!sx_j.nico_holds_an_operation()) { ok = false; break; }
      const std::uintptr_t op_out = sx_j.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_out);
      sout.nico_hold_the_column(j, op_out);
    }
    if (ok) {
      if constexpr (Jacobian) lp += lp_delta;
      return true;
    }
    this->pos_r_ = saved_pos;
    return false;
  }

  template <bool Jacobian, typename LP>
  __attribute__((noinline)) inline bool nico_try_read_stochastic_row_along_cut(
      LP& lp, const Eigen::Index rows, const Eigen::Index cols, matrix_t& out) {
    const Eigen::Index km1 = cols - 1;
    if (rows <= 0 || km1 < 2) return false;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(km1);
    if (!nico_can_chunk_read_span(total, km1)) return false;
    const size_t saved_pos = this->pos_r_;
    check_r_capacity(total);
    const bool from_nuisance = (saved_pos < nuisance_size_);
    const T* base_ptr = nullptr;
    if (from_nuisance) {
      this->pos_r_ += total;
    } else {
      base_ptr = &scalar_ptr_increment(total);
    }
    auto& sout = reinterpret_cast<nico_mst_t&>(out);
    sout.nico_wait_in_rows(rows, cols);
    stan::math::var lp_delta(0.0);
    bool ok = true;
    for (Eigen::Index i = 0; i < rows; i++) {
      vector_t y_i;
      const std::uintptr_t op_in = from_nuisance
          ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                saved_pos + static_cast<size_t>(i), km1, rows)
          : ::nico::auto_chunking::hold_a_read_of_the_parameters(
                base_ptr + i, km1, rows);
      ::nico::auto_chunking::operation_is_shared(op_in);
      reinterpret_cast<nico_vst_t&>(y_i).nico_hold(op_in, km1);
      vector_t x_i = nico_chunked_simplex_vec<Jacobian>(y_i, lp_delta);
      const auto& sx_i = reinterpret_cast<const nico_vst_t&>(x_i);
      if (!sx_i.nico_holds_an_operation()) { ok = false; break; }
      const std::uintptr_t op_out = sx_i.nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_out);
      sout.nico_hold_the_row(i, op_out);
    }
    if (ok) {
      if constexpr (Jacobian) lp += lp_delta;
      return true;
    }
    this->pos_r_ = saved_pos;
    return false;
  }
#endif
  template <typename Ret, bool Jacobian, typename LP,
            require_not_std_vector_t<Ret>* = nullptr,
            require_matrix_t<Ret>* = nullptr>
  inline auto read_constrain_stochastic_column(LP& lp, Eigen::Index rows,
                                               Eigen::Index cols) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      //// (Stan's stochastic_column_constrain run chunk by chunk, functions/stochastic_column_constrain.hpp, when its
      ////  (rows - 1) x cols free values, read as one column in their column-major order, are read by chunks)
      if (rows >= 2 && cols >= 1) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>((rows - 1) * cols);
        if (::nico::chunked_functions::stochastic_column_runs_by_chunks(y, rows - 1, cols)) {
          matrix_t x_held;
          ::nico::chunked_functions::stochastic_column_constrain_by_chunks<Jacobian>(y, rows - 1, cols, &lp,
                                                                                    x_held);
          return x_held;
        }
        this->pos_r_ = saved_pos;
      }
      if (rows >= 2 && cols > 0) {
        const Eigen::Index km1 = rows - 1;
        const size_t total = static_cast<size_t>(km1) * static_cast<size_t>(cols);
        if ((cols >= rows || !::nico::auto_chunking::rows_are_cut(static_cast<long>(km1)))
            && nico_can_chunk_read_span(total, cols)) {
          const size_t saved_pos = this->pos_r_;
          check_r_capacity(total);
          const bool from_nuisance = (saved_pos < nuisance_size_);
          const T* base_ptr = nullptr;
          if (from_nuisance) {
            this->pos_r_ += total;
          } else {
            base_ptr = &scalar_ptr_increment(total);
          }
          {
            matrix_t out;
            auto& sout = reinterpret_cast<nico_mst_t&>(out);
            sout.nico_wait_in_rows(rows, cols);
            vector_t stick_len;
            stan::math::var lp_delta(0.0);
            bool ok = true;
            for (Eigen::Index k = 0; k < km1; k++) {
              vector_t y_k;
              const std::uintptr_t op_in = from_nuisance
                  ? ::nico::auto_chunking::hold_a_strided_nuisance_column(
                        saved_pos + static_cast<size_t>(k), cols, km1)
                  : ::nico::auto_chunking::hold_a_read_of_the_parameters(
                        base_ptr + k, cols, km1);
              ::nico::auto_chunking::operation_is_shared(op_in);
              reinterpret_cast<nico_vst_t&>(y_k).nico_hold(op_in, cols);
              const double eq_share = -std::log(static_cast<double>(km1 - k));
              const vector_t adj_k = stan::math::add(y_k, eq_share);
              const vector_t z_k = stan::math::inv_logit(adj_k);
              const vector_t x_k = (k == 0) ? z_k : stan::math::elt_multiply(stick_len, z_k);
              const auto& sx_k = reinterpret_cast<const nico_vst_t&>(x_k);
              if (!sx_k.nico_holds_an_operation()) { ok = false; break; }
              if constexpr (Jacobian) {
                if (k > 0) lp_delta += stan::math::sum(stan::math::log(stick_len));
                lp_delta -= stan::math::sum(stan::math::log1p_exp(stan::math::multiply(-1.0, adj_k)));
                lp_delta -= stan::math::sum(stan::math::log1p_exp(adj_k));
              }
              stick_len = (k == 0) ? stan::math::subtract(1.0, x_k) : stan::math::subtract(stick_len, x_k);
              const std::uintptr_t op_out = sx_k.nico_operation();
              ::nico::auto_chunking::operation_is_shared(op_out);
              sout.nico_hold_the_row(k, op_out);
            }
            const auto& slast = reinterpret_cast<const nico_vst_t&>(stick_len);
            if (ok && slast.nico_holds_an_operation()) {
              const std::uintptr_t op_last = slast.nico_operation();
              ::nico::auto_chunking::operation_is_shared(op_last);
              sout.nico_hold_the_row(km1, op_last);
              if constexpr (Jacobian) lp += lp_delta;
              return out;
            }
          }
          this->pos_r_ = saved_pos;
        } else {
          matrix_t out;
          if (nico_try_read_stochastic_col_along_cut<Jacobian>(lp, rows, cols, out)) {
            return out;
          }
        }
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::stochastic_column_constrain<Jacobian>(
        this->read<conditional_var_val_t<Ret, matrix_t>>(rows - 1, cols), lp);
  }

  /**
   * Specialization of \ref read_constrain_stochastic_column for `std::vector`
   * return types.
   *
   * <p>See <code>stan::math::stochastic_column_constrain(T,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Standard vector of matrices transformed to have simplixes along the
   * columns.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_stochastic_column(LP& lp, const size_t vecsize,
                                               Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const Eigen::Index R = static_cast<Eigen::Index>(std::get<0>(dims));
      const Eigen::Index C = static_cast<Eigen::Index>(std::get<1>(dims));
      if (R >= 2 && C >= 1) {
        const Eigen::Index n_free = (R - 1) * C;
        std::decay_t<Ret> ret_fast;
        auto fn = [R, C](const auto& u, auto& lp_loc) {
          using S = stan::scalar_type_t<std::decay_t<decltype(u)>>;
          return stan::math::stochastic_column_constrain<Jacobian>(
              Eigen::Map<const Eigen::Matrix<S, -1, -1>>(u.data(), R - 1, C),
              lp_loc);
        };
        if (nico_try_read_constrain_matrix_array<Jacobian, Ret>(
                lp, vecsize, R, C, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<matrix_t>>::value
                  && sizeof...(Sizes) == 3) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index R = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index C = static_cast<Eigen::Index>(std::get<2>(dims));
      if (R >= 2 && C >= 1) {
        const Eigen::Index n_free = (R - 1) * C;
        std::decay_t<Ret> ret_fast;
        auto fn = [R, C](const auto& u, auto& lp_loc) {
          using S = stan::scalar_type_t<std::decay_t<decltype(u)>>;
          return stan::math::stochastic_column_constrain<Jacobian>(
              Eigen::Map<const Eigen::Matrix<S, -1, -1>>(u.data(), R - 1, C),
              lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, R, C, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("stochastic_column_constrain of an array",
                                                                   static_cast<long>(vecsize)
                                                                       * static_cast<long>(nico_total_elems(sizes...)));
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_stochastic_column<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Return the next object transformed to a matrix with simplexes along the
   * rows
   *
   * <p>See <code>stan::math::stochastic_row_constrain(T,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param rows Rows of matrix
   * @param cols Cols of matrix
   */
  template <typename Ret, bool Jacobian, typename LP,
            require_not_std_vector_t<Ret>* = nullptr,
            require_matrix_t<Ret>* = nullptr>
  inline auto read_constrain_stochastic_row(LP& lp, Eigen::Index rows,
                                            Eigen::Index cols) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value && std::is_same<std::decay_t<Ret>, matrix_t>::value) {
      //// (Stan's stochastic_row_constrain run chunk by chunk, functions/stochastic_row_constrain.hpp, when its
      ////  rows x (cols - 1) free values, read as one column in their column-major order, are read by chunks)
      if (rows >= 1 && cols >= 2) {
        const size_t saved_pos = this->pos_r_;
        const vector_t y = this->read<vector_t>(rows * (cols - 1));
        if (::nico::chunked_functions::stochastic_row_runs_by_chunks(y, rows, cols - 1)) {
          matrix_t x_held;
          ::nico::chunked_functions::stochastic_row_constrain_by_chunks<Jacobian>(y, rows, cols - 1, &lp, x_held);
          return x_held;
        }
        this->pos_r_ = saved_pos;
      }
      if (rows > 0 && cols >= 2) {
        const Eigen::Index km1 = cols - 1;
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(km1);
        if ((rows >= cols || !::nico::auto_chunking::rows_are_cut(static_cast<long>(km1)))
            && nico_can_chunk_read_span(total, rows)) {
          const size_t saved_pos = this->pos_r_;
          check_r_capacity(total);
          const bool from_nuisance = (saved_pos < nuisance_size_);
          const T* base_ptr = nullptr;
          if (from_nuisance) {
            this->pos_r_ += total;
          } else {
            base_ptr = &scalar_ptr_increment(total);
          }
          matrix_t out;
          auto& sout = reinterpret_cast<nico_mst_t&>(out);
          sout.nico_wait(rows, cols);
          vector_t stick_len;
          stan::math::var lp_delta(0.0);
          bool ok = true;
          for (Eigen::Index k = 0; k < km1; k++) {
            vector_t y_k;
            if (from_nuisance) {
              reinterpret_cast<nico_vst_t&>(y_k).nico_hold(
                  ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(
                      saved_pos + static_cast<size_t>(k) * static_cast<size_t>(rows), rows),
                  rows);
            } else {
              ::nico::auto_chunking::view_of_the_parameters(y_k, base_ptr + k * rows, rows);
            }
            const double eq_share = -std::log(static_cast<double>(km1 - k));
            const vector_t adj_k = stan::math::add(y_k, eq_share);
            const vector_t z_k = stan::math::inv_logit(adj_k);
            const vector_t x_k = (k == 0) ? z_k : stan::math::elt_multiply(stick_len, z_k);
            const auto& sx_k = reinterpret_cast<const nico_vst_t&>(x_k);
            if (!sx_k.nico_holds_an_operation()) { ok = false; break; }
            if constexpr (Jacobian) {
              if (k > 0) lp_delta += stan::math::sum(stan::math::log(stick_len));
              lp_delta -= stan::math::sum(stan::math::log1p_exp(stan::math::multiply(-1.0, adj_k)));
              lp_delta -= stan::math::sum(stan::math::log1p_exp(adj_k));
            }
            stick_len = (k == 0) ? stan::math::subtract(1.0, x_k) : stan::math::subtract(stick_len, x_k);
            const std::uintptr_t op_out = sx_k.nico_operation();
            ::nico::auto_chunking::operation_is_shared(op_out);
            sout.nico_hold_the_column(k, op_out);
          }
          const auto& slast = reinterpret_cast<const nico_vst_t&>(stick_len);
          if (ok && slast.nico_holds_an_operation()) {
            const std::uintptr_t op_last = slast.nico_operation();
            ::nico::auto_chunking::operation_is_shared(op_last);
            sout.nico_hold_the_column(km1, op_last);
            if constexpr (Jacobian) lp += lp_delta;
            return out;
          }
          this->pos_r_ = saved_pos;
        } else {
          matrix_t out;
          if (nico_try_read_stochastic_row_along_cut<Jacobian>(lp, rows, cols, out)) {
            return out;
          }
        }
      }
    }
#endif
    NICO_STANS_OWN_BODY
    return stan::math::stochastic_row_constrain<Jacobian>(
        this->read<conditional_var_val_t<Ret, matrix_t>>(rows, cols - 1), lp);
  }

  /**
   * Specialization of \ref read_constrain_stochastic_row for `std::vector`
   * return types.
   *
   * <p>See <code>stan::math::stochastic_row_constrain(T,T&)</code>.
   *
   * @tparam Ret The type to return.
   * @tparam Jacobian Whether to increment the log of the absolute Jacobian
   * determinant of the transform.
   * @tparam LP Type of log probability.
   * @tparam Sizes A parameter pack of integral types.
   * @param lp The reference to the variable holding the log
   * probability to increment.
   * @param vecsize The size of the return vector.
   * @param sizes Pack of integrals to use to construct the return's type.
   * @return Standard vector of matrices transformed to have simplixes along the
   * columns.
   */
  template <typename Ret, bool Jacobian, typename LP, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_constrain_stochastic_row(LP& lp, const size_t vecsize,
                                            Sizes... sizes) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, matrix_t>::value
                  && sizeof...(Sizes) == 2) {
      std::tuple<Sizes...> dims(sizes...);
      const Eigen::Index R = static_cast<Eigen::Index>(std::get<0>(dims));
      const Eigen::Index C = static_cast<Eigen::Index>(std::get<1>(dims));
      if (R >= 1 && C >= 2) {
        const Eigen::Index n_free = R * (C - 1);
        std::decay_t<Ret> ret_fast;
        auto fn = [R, C](const auto& u, auto& lp_loc) {
          using S = stan::scalar_type_t<std::decay_t<decltype(u)>>;
          return stan::math::stochastic_row_constrain<Jacobian>(
              Eigen::Map<const Eigen::Matrix<S, -1, -1>>(u.data(), R, C - 1),
              lp_loc);
        };
        if (nico_try_read_constrain_matrix_array<Jacobian, Ret>(
                lp, vecsize, R, C, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
    if constexpr (is_var<T>::value
                  && std::is_same<std::decay_t<value_type_t<Ret>>, std::vector<matrix_t>>::value
                  && sizeof...(Sizes) == 3) {
      std::tuple<Sizes...> dims(sizes...);
      const size_t inner_m = static_cast<size_t>(std::get<0>(dims));
      const Eigen::Index R = static_cast<Eigen::Index>(std::get<1>(dims));
      const Eigen::Index C = static_cast<Eigen::Index>(std::get<2>(dims));
      if (R >= 1 && C >= 2) {
        const Eigen::Index n_free = R * (C - 1);
        std::decay_t<Ret> ret_fast;
        auto fn = [R, C](const auto& u, auto& lp_loc) {
          using S = stan::scalar_type_t<std::decay_t<decltype(u)>>;
          return stan::math::stochastic_row_constrain<Jacobian>(
              Eigen::Map<const Eigen::Matrix<S, -1, -1>>(u.data(), R, C - 1),
              lp_loc);
        };
        if (nico_try_read_constrain_nested2d_array<Jacobian, Ret>(
                lp, vecsize, inner_m, R, C, n_free, fn, ret_fast)) {
          return ret_fast;
        }
      }
    }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (sweep B: no route above took the array; Stan's read of its vecsize pieces makes every element of it during
    ////  sampling, so above min(48, chunk_size - 1) elements of the whole array it stops by name)
    if constexpr (is_var<T>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("stochastic_row_constrain of an array",
                                                                   static_cast<long>(vecsize)
                                                                       * static_cast<long>(nico_total_elems(sizes...)));
    }
#endif
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          this->read_constrain_stochastic_row<value_type_t<Ret>, Jacobian>(
              lp, sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized lower bounded variable and unconstrain it
   *
   * @tparam Ret Type of output
   * @tparam L Type of lower bound
   * @tparam Sizes Types of dimensions of output
   * @param lb Lower bound
   * @param sizes dimensions
   * @return Unconstrained variable
   */
  template <typename Ret, typename L, typename... Sizes>
  inline auto read_free_lb(const L& lb, Sizes... sizes) {
    return stan::math::lb_free(this->read<Ret>(sizes...), lb);
  }

  /**
   * Read a serialized lower bounded variable and unconstrain it
   *
   * @tparam Ret Type of output
   * @tparam U Type of upper bound
   * @tparam Sizes Types of dimensions of output
   * @param ub Upper bound
   * @param sizes dimensions
   * @return Unconstrained variable
   */
  template <typename Ret, typename U, typename... Sizes>
  inline auto read_free_ub(const U& ub, Sizes... sizes) {
    return stan::math::ub_free(this->read<Ret>(sizes...), ub);
  }

  /**
   * Read a serialized bounded variable and unconstrain it
   *
   * @tparam Ret Type of output
   * @tparam L Type of lower bound
   * @tparam U Type of upper bound
   * @tparam Sizes Types of dimensions of output
   * @param lb Lower bound
   * @param ub Upper bound
   * @param sizes dimensions
   * @return Unconstrained variable
   */
  template <typename Ret, typename L, typename U, typename... Sizes>
  inline auto read_free_lub(const L& lb, const U& ub, Sizes... sizes) {
    return stan::math::lub_free(this->read<Ret>(sizes...), lb, ub);
  }

  /**
   * Read a serialized offset-multiplied variable and unconstrain it
   *
   * @tparam Ret Type of output
   * @tparam O Type of offset
   * @tparam M Type of multiplier
   * @tparam Sizes Types of dimensions of output
   * @param offset Offset
   * @param multiplier Multiplier
   * @param sizes dimensions
   * @return Unconstrained variable
   */
  template <typename Ret, typename O, typename M, typename... Sizes>
  inline auto read_free_offset_multiplier(const O& offset, const M& multiplier,
                                          Sizes... sizes) {
    return stan::math::offset_multiplier_free(this->read<Ret>(sizes...), offset,
                                              multiplier);
  }

  /**
   * Read a serialized unit vector and unconstrain it
   *
   * @tparam Ret Type of output
   * @return Unconstrained vector
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_unit_vector(size_t size) {
    return stan::math::unit_vector_free(this->read<Ret>(size));
  }

  /**
   * Read serialized unit vectors and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained vectors
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_unit_vector(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_unit_vector<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized simplex and unconstrain it
   *
   * @tparam Ret Type of output
   * @return Unconstrained vector
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_simplex(size_t size) {
    return stan::math::simplex_free(this->read<Ret>(size));
  }

  /**
   * Read serialized simplices and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained vectors
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_simplex(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_simplex<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized sum_to_zero vector and unconstrain it
   *
   * @tparam Ret Type of output
   * @return Unconstrained vector
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_sum_to_zero(size_t size) {
    return stan::math::sum_to_zero_free(this->read<Ret>(size));
  }

  /**
   * Read serialized zero-sum vectors and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained vectors
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_sum_to_zero(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_sum_to_zero<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized ordered and unconstrain it
   *
   * @tparam Ret Type of output
   * @return Unconstrained vector
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_ordered(size_t size) {
    return stan::math::ordered_free(this->read<Ret>(size));
  }

  /**
   * Read serialized ordered vectors and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained vectors
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_ordered(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_ordered<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized positive ordered vector and unconstrain it
   *
   * @tparam Ret Type of output
   * @return Unconstrained vector
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_positive_ordered(size_t size) {
    return stan::math::positive_ordered_free(this->read<Ret>(size));
  }

  /**
   * Read serialized positive ordered vectors and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained vectors
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_positive_ordered(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_positive_ordered<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized covariance matrix cholesky factor and unconstrain it
   *
   * @tparam Ret Type of output
   * @param M Rows of matrix
   * @param N Cols of matrix
   * @return Unconstrained matrix
   */
  template <typename Ret>
  inline auto read_free_cholesky_factor_cov(Eigen::Index M, Eigen::Index N) {
    return stan::math::cholesky_factor_free(this->read<Ret>(M, N));
  }

  /**
   * Read serialized covariance matrix cholesky factors and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained matrices
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_cholesky_factor_cov(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          read_free_cholesky_factor_cov<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized covariance matrix cholesky factor and unconstrain it
   *
   * @tparam Ret Type of output
   * @param M Rows/Cols of matrix
   * @return Unconstrained matrix
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_cholesky_factor_corr(size_t M) {
    return stan::math::cholesky_corr_free(this->read<Ret>(M, M));
  }

  /**
   * Read serialized correlation matrix cholesky factors and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained matrices
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_cholesky_factor_corr(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          read_free_cholesky_factor_corr<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized covariance matrix cholesky factor and unconstrain it
   *
   * @tparam Ret Type of output
   * @param M Rows/Cols of matrix
   * @return Unconstrained matrix
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_cov_matrix(size_t M) {
    return stan::math::cov_matrix_free(this->read<Ret>(M, M));
  }

  /**
   * Read serialized covariance matrices and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained matrices
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_cov_matrix(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_cov_matrix<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized covariance matrix cholesky factor and unconstrain it
   *
   * @tparam Ret Type of output
   * @param M Rows/Cols of matrix
   * @return Unconstrained matrix
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_corr_matrix(size_t M) {
    return stan::math::corr_matrix_free(this->read<Ret>(M, M));
  }

  /**
   * Read serialized correlation matrices and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained matrices
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_corr_matrix(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_corr_matrix<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized column simplex matrix and unconstrain it
   *
   * @tparam Ret Type of output
   * @param rows Rows of matrix
   * @param cols Cols of matrix
   * @return Unconstrained matrix
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_stochastic_column(size_t rows, size_t cols) {
    return stan::math::stochastic_column_free(this->read<Ret>(rows, cols));
  }

  /**
   * Read serialized column simplex matrices and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained matrices
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_stochastic_column(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(
          read_free_stochastic_column<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }

  /**
   * Read a serialized row simplex matrix and unconstrain it
   *
   * @tparam Ret Type of output
   * @param rows Rows of matrix
   * @param cols Cols of matrix
   * @return Unconstrained matrix
   */
  template <typename Ret, require_not_std_vector_t<Ret>* = nullptr>
  inline auto read_free_stochastic_row(size_t rows, size_t cols) {
    return stan::math::stochastic_row_free(this->read<Ret>(rows, cols));
  }

  /**
   * Read serialized row simplex matrices and unconstrain them
   *
   * @tparam Ret Type of output
   * @tparam Sizes Types of dimensions of output
   * @param vecsize Vector size
   * @param sizes dimensions
   * @return Unconstrained matrices
   */
  template <typename Ret, typename... Sizes,
            require_std_vector_t<Ret>* = nullptr>
  inline auto read_free_stochastic_row(size_t vecsize, Sizes... sizes) {
    std::decay_t<Ret> ret;
    ret.reserve(vecsize);
    for (size_t i = 0; i < vecsize; ++i) {
      ret.emplace_back(read_free_stochastic_row<value_type_t<Ret>>(sizes...));
    }
    return ret;
  }
};

}  // namespace io
}  // namespace stan

#endif
