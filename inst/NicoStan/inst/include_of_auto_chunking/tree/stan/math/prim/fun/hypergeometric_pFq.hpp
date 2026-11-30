#ifndef STAN_MATH_PRIM_FUN_HYPERGEOMETRIC_PFQ_HPP
#define STAN_MATH_PRIM_FUN_HYPERGEOMETRIC_PFQ_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err/check_not_nan.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <boost/math/special_functions/hypergeometric_pFq.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstddef>
#endif

namespace stan {
namespace math {

#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {
//// (the numbers of the a's and of the b's of one call, read in place as boost's two sequences (value_type, begin, end
////  and size, all boost's hypergeometric_pFq reads of them): one type for both, of the call's pair of vectors as they
////  are (a plain column, a column of vars behind .val(), or an expression such as add(a, 1.0)), each read the vector's
////  own coeff(i), inlined into boost's series. Boost takes one sequence type for the a's and the b's, so the type is of
////  the pair and a flag says which of the two a sequence reads. No container: the vectors are the caller's.
////  (Before: one type for every vector, holding a const void* and a function pointer, made each of the 5 reads of a
////  series step an opaque indirect call that no instantiation of boost's series could inline and around which every
////  live floating-point register is spilled: beta_neg_binomial_lccdf ran about 4x slower an element than stock, whose
////  std::vector<double> boost reads as plain loads.)
template <typename Va, typename Vb>
struct numbers_of_a_vector_in_place {
  typedef double value_type;
  const Va* a;
  const Vb* b;
  bool of_b;
  Eigen::Index n;
  struct const_iterator {
    const numbers_of_a_vector_in_place* sequence;
    Eigen::Index i;
    double operator*() const {
      return sequence->of_b ? static_cast<double>(sequence->b->coeff(i))
                            : static_cast<double>(sequence->a->coeff(i));
    }
    const_iterator& operator++() {
      ++i;
      return *this;
    }
    bool operator!=(const const_iterator& other) const { return i != other.i; }
    bool operator==(const const_iterator& other) const { return i == other.i; }
  };
  const_iterator begin() const { return const_iterator{this, 0}; }
  const_iterator end() const { return const_iterator{this, n}; }
  std::size_t size() const { return static_cast<std::size_t>(n); }
};
template <typename Va, typename Vb>
inline numbers_of_a_vector_in_place<Va, Vb> numbers_in_place(const Va& a, const Vb& b, const bool of_b) {
  return numbers_of_a_vector_in_place<Va, Vb>{&a, &b, of_b, of_b ? b.size() : a.size()};
}
}  // namespace internal
#endif

/**
 * Returns the generalized hypergeometric function applied to the
 * input arguments:
 * \f$_pF_q(a_1,...,a_p;b_1,...,b_q;z)\f$
 *
 * This function is not intended to be exposed to end users, only
 * used for p & q values that are stable with the grad_pFq
 * implementation.
 *
 * See 'grad_pFq.hpp' for the derivatives wrt each parameter
 *
 * @param[in] a Vector of 'a' arguments to function
 * @param[in] b Vector of 'b' arguments to function
 * @param[in] z Scalar z argument
 * @return Generalized hypergeometric function
 */
template <typename Ta, typename Tb, typename Tz,
          require_all_eigen_st<std::is_arithmetic, Ta, Tb>* = nullptr,
          require_arithmetic_t<Tz>* = nullptr>
return_type_t<Ta, Tb, Tz> hypergeometric_pFq(const Ta& a, const Tb& b,
                                             const Tz& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the parameter vectors read where they are, no copy made)
  const auto& a_ref = a;
  const auto& b_ref = b;
#else
  plain_type_t<Ta> a_ref = a;
  plain_type_t<Tb> b_ref = b;
#endif
  check_finite("hypergeometric_pFq", "a", a_ref);
  check_finite("hypergeometric_pFq", "b", b_ref);
  check_finite("hypergeometric_pFq", "z", z);

  check_not_nan("hypergeometric_pFq", "a", a_ref);
  check_not_nan("hypergeometric_pFq", "b", b_ref);
  check_not_nan("hypergeometric_pFq", "z", z);

  bool condition_1 = (a_ref.size() > (b_ref.size() + 1)) && (z != 0);
  bool condition_2 = (a_ref.size() == (b_ref.size() + 1)) && (std::fabs(z) > 1);

  if (condition_1 || condition_2) {
    std::stringstream msg;
    msg << "hypergeometric function pFq does not meet convergence "
        << "conditions with given arguments. "
        << "a: " << a_ref << ", b: " << b_ref << ", "
        << ", z: " << z;
    throw std::domain_error(msg.str());
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  return boost::math::hypergeometric_pFq(internal::numbers_in_place(a_ref, b_ref, false),
                                         internal::numbers_in_place(a_ref, b_ref, true), z);
#else
  return boost::math::hypergeometric_pFq(
      std::vector<double>(a_ref.data(), a_ref.data() + a_ref.size()),
      std::vector<double>(b_ref.data(), b_ref.data() + b_ref.size()), z);
#endif
}
}  // namespace math
}  // namespace stan
#endif
