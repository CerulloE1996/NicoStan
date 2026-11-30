#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// The one entry every Stan Math function of the Stan language makes before its own body (written into each by
//// one script, the same lines for every function, with the function's name and its propto).
//// every_call_may_be_taken (a constant): may a call of these types be taken; every_call_is_taken<name> (the
//// call): does auto-chunking have the operation of this name for these operands, their rows cut;
//// every_call_taken<plain, name, propto>: the operation bound into the pool (its result a vector holding the
//// operation), or a closing run chunk by chunk. A call not taken runs its own body as Stan runs it. Included
//// from inside Stan Math's headers before their own includes: the types are told apart by what they hold (a var
//// by its vari, an Eigen container by its Scalar and PlainObject), and the functions are only declared here
//// (defined in operations.hpp).
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/names_of_the_calls.hpp>

#include <type_traits>
#include <utility>
#include <vector>

namespace nico {
namespace chunked_var {

////
//// ---- The types a call may be taken with ------------------------------------------------------------------
////
//// (a var of one value: its vari, and a value that is a number; a var of a matrix is not one)
template <typename T, typename = void>
struct every_call_is_a_var : std::false_type {};
template <typename T>
struct every_call_is_a_var<T, std::void_t<decltype(std::declval<const T&>().vi_),
                                          decltype(std::declval<const T&>().val())>>
    : std::is_arithmetic<std::decay_t<decltype(std::declval<const T&>().val())>> {};

template <typename T, typename = void>
struct every_call_is_an_eigen : std::false_type {};
template <typename T>
struct every_call_is_an_eigen<T, std::void_t<typename T::Scalar, typename T::PlainObject,
                                             decltype(T::RowsAtCompileTime)>> : std::true_type {};

template <typename T, bool = every_call_is_an_eigen<T>::value>
struct every_call_is_a_var_eigen : std::false_type {};
template <typename T>
struct every_call_is_a_var_eigen<T, true> : every_call_is_a_var<typename T::Scalar> {};

template <typename T, bool = every_call_is_an_eigen<T>::value>
struct every_call_is_a_number_eigen : std::false_type {};
template <typename T>
struct every_call_is_a_number_eigen<T, true> : std::is_arithmetic<typename T::Scalar> {};

//// (a structure-of-arrays var of an Eigen container of arithmetic values, e.g. stan::math::var_value<Eigen::Matrix<double, -1, 1>>)
template <typename T, typename = void>
struct every_call_is_a_var_matrix : std::false_type {};
template <typename T>
struct every_call_is_a_var_matrix<
    T,
    std::void_t<
        typename T::value_type,
        typename T::value_type::Scalar,
        decltype(std::declval<const T&>().vi_),
        decltype(std::declval<const T&>().val()),
        decltype(std::declval<const T&>().adj())>>
    : std::integral_constant<
          bool,
          every_call_is_an_eigen<typename T::value_type>::value
              && std::is_arithmetic<typename T::value_type::Scalar>::value> {};

template <typename T>
struct every_call_is_a_number_array : std::false_type {};
template <typename S, typename A>
struct every_call_is_a_number_array<std::vector<S, A>> : std::is_arithmetic<S> {};

template <typename T>
struct every_call_is_a_var_array : std::false_type {};
template <typename S, typename A>
struct every_call_is_a_var_array<std::vector<S, A>> : every_call_is_a_var<S> {};

template <typename T>
struct every_call_is_a_2d_var_array : std::false_type {};
template <typename S, typename A1, typename A2>
struct every_call_is_a_2d_var_array<std::vector<std::vector<S, A1>, A2>> : every_call_is_a_var<S> {};

template <typename E, bool = every_call_is_an_eigen<E>::value>
struct every_call_is_an_eigen_vec : std::false_type {};
template <typename E>
struct every_call_is_an_eigen_vec<E, true>
    : std::integral_constant<bool, (E::RowsAtCompileTime == 1 || E::ColsAtCompileTime == 1)> {};

template <typename T>
struct every_call_is_an_eigen_vec_array : std::false_type {};
template <typename E, typename A>
struct every_call_is_an_eigen_vec_array<std::vector<E, A>>
    : every_call_is_an_eigen_vec<E> {};

template <typename T>
struct every_call_is_a_var_eigen_vec_array : std::false_type {};
template <typename E, typename A>
struct every_call_is_a_var_eigen_vec_array<std::vector<E, A>>
    : std::integral_constant<bool, every_call_is_an_eigen_vec<E>::value
                                       && every_call_is_a_var_eigen<E>::value> {};

template <typename T>
struct every_call_takes_the_argument
    : std::integral_constant<bool, std::is_arithmetic<T>::value || every_call_is_a_var<T>::value
                                       || every_call_is_a_var_matrix<T>::value
                                       || every_call_is_an_eigen<T>::value || every_call_is_a_number_array<T>::value
                                       || every_call_is_a_var_array<T>::value
                                       || every_call_is_a_2d_var_array<T>::value
                                       || every_call_is_an_eigen_vec_array<T>::value
                                       || std::is_pointer<T>::value> {};

//// (an Eigen expression as the plain container it is evaluated into, anything else as it is)
template <typename R, bool = every_call_is_an_eigen<std::decay_t<R>>::value>
struct plain_result_of_every_call {

      using type = std::decay_t<R>;

};
template <typename R>
struct plain_result_of_every_call<R, true> {

      using object = typename std::decay_t<R>::PlainObject;
      using type = std::conditional_t<every_call_is_a_var<typename object::Scalar>::value
                                          && object::RowsAtCompileTime == -1
                                          && object::ColsAtCompileTime == -1,
                                      Eigen::Matrix<typename object::Scalar, -1, -1, 0>, object>;

};
template <typename R>
using plain_result_of_every_call_t = typename plain_result_of_every_call<R>::type;

//// (a result the connection makes: a var, a column vector of vars, an array of vars (to_array_1d of a held
//// vector), an int (rank's count) or the indices of a sort)
template <typename P, bool = every_call_is_an_eigen<P>::value>
struct every_call_makes_the_result
    : std::integral_constant<bool, every_call_is_a_var<P>::value || std::is_same<P, int>::value
                                       || std::is_same<P, std::vector<int>>::value
                                       || every_call_is_a_var_array<P>::value
                                       || every_call_is_a_2d_var_array<P>::value
                                       || every_call_is_a_var_eigen_vec_array<P>::value> {};
template <typename P>
struct every_call_makes_the_result<P, true>
    : std::integral_constant<bool,
          (every_call_is_a_var<typename P::Scalar>::value
           && ((P::RowsAtCompileTime == -1
                && (P::ColsAtCompileTime == 1 || P::ColsAtCompileTime == -1))
               || (P::RowsAtCompileTime == 1 && P::ColsAtCompileTime == -1)))
          || (std::is_same<typename P::Scalar, double>::value
              && P::RowsAtCompileTime == -1 && P::ColsAtCompileTime == -1)> {};

//// (a container of vars among the operands, or a var with a container of numbers, e.g. a parameter times a data vector)
template <typename R, typename... P>
struct every_call_may_be_taken
    : std::integral_constant<bool, every_call_makes_the_result<plain_result_of_every_call_t<R>>::value
                                       && ((every_call_is_a_var_eigen<std::decay_t<P>>::value || ...)
                                           || (every_call_is_a_var_matrix<std::decay_t<P>>::value || ...)
                                           || (every_call_is_a_var_array<std::decay_t<P>>::value || ...)
                                           || (every_call_is_a_2d_var_array<std::decay_t<P>>::value || ...)
                                           || (every_call_is_a_var_eigen_vec_array<std::decay_t<P>>::value || ...)
                                           || ((every_call_is_a_var<std::decay_t<P>>::value || ...)
                                               && (((every_call_is_a_number_eigen<std::decay_t<P>>::value
                                                     || every_call_is_a_number_array<std::decay_t<P>>::value
                                                     || every_call_is_an_eigen_vec_array<std::decay_t<P>>::value)
                                                    || ...)
                                                   || every_call_is_a_var_eigen<plain_result_of_every_call_t<R>>::value
                                                   || every_call_is_a_var_array<plain_result_of_every_call_t<R>>::value
                                                   || every_call_is_a_2d_var_array<plain_result_of_every_call_t<R>>::value)))
                                       && (every_call_takes_the_argument<std::decay_t<P>>::value && ...)> {};

//// (row results use their descriptor-aware product or transpose route)
template <typename R, bool = every_call_is_a_var_eigen<plain_result_of_every_call_t<R>>::value>
struct every_call_makes_a_row_product : std::false_type {};
template <typename R>
struct every_call_makes_a_row_product<R, true>
    : std::integral_constant<bool, plain_result_of_every_call_t<R>::RowsAtCompileTime == 1
                                       && plain_result_of_every_call_t<R>::ColsAtCompileTime == -1> {};

//// (an operand that is a moved matrix of vars: Stan's own body would move it onto its object stack, a heap block per
//// call; given as a reference instead, Stan copies it onto the arena, as it does with the arena matrix it returns)
template <typename P, bool = std::is_rvalue_reference<P>::value && every_call_is_a_var_eigen<std::decay_t<P>>::value>
struct every_call_is_a_moved_matrix_of_vars : std::false_type {};
template <typename P>
struct every_call_is_a_moved_matrix_of_vars<P, true>
    : std::is_same<std::decay_t<P>, typename std::decay_t<P>::PlainObject> {};
template <typename... P>
struct every_call_is_given_a_moved_matrix_of_vars
    : std::integral_constant<bool, (every_call_is_a_moved_matrix_of_vars<P>::value || ...)> {};

//// Stan's own body of a call not taken, run as Stan runs it (a call that makes vars: its vectors of numbers on the
//// tape while it runs)
template <typename F>
inline std::invoke_result_t<const F&> stans_own_body(const F& f);

template <typename Plain, call name, typename... P>
inline bool every_call_is_taken(const P&... p);

//// (more than one chunk: the model's rows are cut; a fused NicoSIMD function hands its call to auto-chunking only
//// then, its own kernels run the call whole otherwise)
inline bool every_call_runs_in_chunks();

//// (what a taken call gives: its plain result, but for a sort of the indices a reference to an array of integers
//// that is a view of storage made once, so no array is made by the call)
template <typename Plain, call name>
using result_of_every_call_taken
    = std::conditional_t<std::is_same<Plain, std::vector<int>>::value
                             && (name == call::of_sort_indices_asc || name == call::of_sort_indices_desc),
                         const std::vector<int>&, Plain>;

template <typename Plain, call name, bool propto, typename F, typename... P>
inline result_of_every_call_taken<Plain, name> every_call_taken(const F& f,
                                                                const P&... p);

//// (Stan's rep_array(x, n) of an integer: n times x filled into storage made once, a view of them given by
//// reference, no array made)
inline const std::vector<int>& integers_repeated(int value,
                                                 std::size_t n);

//// (the indices Stan's own body of a sort made, for a call that gives its indices by reference: copied into
//// storage made once, a view of them given)
inline const std::vector<int>& indices_of_stans_own_body(const std::vector<int>& made);

template <typename P>
inline void check_finite_input(const char* function,
                                const char* name,
                                const P& input);

////
//// ---- A sum over rows handed by a library function -------------------------------------------------------------------------------
////
//// (its value the sum, over the rows of an M x C matrix, of terms that read only their own rows of it and their own
//// values of a ragged vector, each row's values one after the other; the library counts the ragged values of rows
//// b, ..., b + n - 1, gives a chunk's value with its derivatives by the chunk's rows (column j at j * n) and by
//// its ragged values written into its buffers, and adds its small parameters' derivatives of the chunk, times the
//// seed, into their adjoints; prepare points the buffers at the library's own storage of the largest chunk)
struct a_sum_over_rows {

      void* library = nullptr;
      long (*ragged_values_of_the_rows)(void* library,
                                        long b,
                                        long n) = nullptr;
      void (*prepare)(void* library,
                      long largest_rows,
                      long largest_ragged) = nullptr;
      double (*forward)(void* library,
                        long b,
                        long n,
                        const double* const* columns,
                        const double* ragged) = nullptr;
      void (*give_the_small_adjoints)(void* library,
                                      double seed) = nullptr;
      double* derivatives_of_the_columns = nullptr;
      double* derivatives_of_the_ragged = nullptr;
      double* values_of_the_ragged = nullptr;

};

struct a_scalar_pair_from_NicoSIMD {

      double (*value)(double, double) = nullptr;
      void (*adjoints)(double, double, double, bool, bool, double, double&, double&) = nullptr;
      void* (*replay)(double, void*, double, void*) = nullptr;

};
//// (the addresses of the two functions, the same for every chain: one pair for the program, set where the function's
////  file is included, never per chain)
inline a_scalar_pair_from_NicoSIMD nico_scalar_log_sum_exp;
inline a_scalar_pair_from_NicoSIMD nico_scalar_std_normal_log_qf;

//// A scalar call (log_sum_exp, +, -, *, /) of a var that holds a row of an operation or a value of such a call:
//// recorded as one value of the scalar backbone, made a var only where something reads it
template <typename A, typename B>
inline bool scalar_call_reads_a_handle(const A& a,
                                       const B& b);

template <typename R, call name, typename A, typename B>
__attribute__((always_inline)) inline R scalar_call_recorded(const A& a,
                                                             const B& b);

template <typename R, call name, typename A>
__attribute__((always_inline)) inline R scalar_call_recorded(const A& a);

}  // namespace chunked_var
}  // namespace nico
