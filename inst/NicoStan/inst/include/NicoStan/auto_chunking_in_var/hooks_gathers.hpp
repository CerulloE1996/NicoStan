#pragma once
////
//// ---- Hooks of the gathers: which calls auto-chunking takes over (declarations only) ----
////
//// x[idx] with idx a multi-index (an integer array of R rows) and x a stored container of var with J rows: a
//// vector, or one column of a matrix (x[idx, k]). Anything else (data, arrays, a deferred expression, x[idx] of
//// an array) is not taken over and runs as Stan runs it.
////
#include <type_traits>
#include <utility>

namespace stan {
namespace model {
struct index_uni;
struct index_multi;
}  // namespace model
}  // namespace stan

namespace nico {
namespace chunked_var {

struct tag_gather_vector {};
struct tag_gather_matrix_column {};

//// stored coefficients of var (a vector, a matrix, a map or a block of one): data() gives the var themselves
template <typename T, typename = void>
struct has_stored_var_coefficients : std::false_type {};
template <typename T>
struct has_stored_var_coefficients<T, std::void_t<decltype(std::declval<const std::decay_t<T>&>().data()),
                                                  typename std::decay_t<T>::Scalar>>
    : std::integral_constant<bool, stan::is_var<typename std::decay_t<T>::Scalar, void>::value
                                   && std::is_pointer<decltype(std::declval<const std::decay_t<T>&>()
                                                                   .data())>::value> {};

template <typename T, typename = void>
struct is_dynamic_matrix : std::false_type {};
template <typename T>
struct is_dynamic_matrix<T, std::void_t<decltype(std::decay_t<T>::ColsAtCompileTime),
                                        decltype(std::decay_t<T>::RowsAtCompileTime)>>
    : std::integral_constant<bool, std::decay_t<T>::ColsAtCompileTime == -1
                                   && std::decay_t<T>::RowsAtCompileTime == -1> {};

//// vector[multi]: a stored vector of var read at an integer array
template <typename X, typename I>
struct hook<tag_gather_vector, X, I> {
      static constexpr bool takes_over = is_column_vector<X>::value && has_stored_var_coefficients<X>::value
                                         && !is_chunked_v<X>
                                         && std::is_same<std::decay_t<I>, stan::model::index_multi>::value;
      template <typename V, typename J>
      static auto apply(const V& x, const char* name, const J& idx);
};

//// matrix[multi, uni]: one column of a stored matrix of var read at an integer array
template <typename X, typename I, typename U>
struct hook<tag_gather_matrix_column, X, I, U> {
      static constexpr bool takes_over = is_dynamic_matrix<X>::value && has_stored_var_coefficients<X>::value
                                         && !is_chunked_v<X>
                                         && std::is_same<std::decay_t<I>, stan::model::index_multi>::value
                                         && std::is_same<std::decay_t<U>, stan::model::index_uni>::value;
      template <typename V, typename J, typename K>
      static auto apply(const V& x, const char* name, const J& row_idx, const K& col_idx);
};

}  // namespace chunked_var
}  // namespace nico
