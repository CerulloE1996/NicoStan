#pragma once
//// fmod of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/fmod.hpp (value std::fmod(a, b); its reverse, when neither a nor b is NaN,
//// a.adj() += vi.adj() and b.adj() -= vi.adj() * trunc(a / b); when either is NaN it sets each adjoint to NaN, here
//// the partial NaN, which turns the adjoint into NaN the same way). Stan's number-var form takes trunc(a / b) through
//// an int (int d = std::trunc(a / b)); here it stays a double, the same number wherever that int is defined
//// (|a / b| below 2^31). Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

struct fmod_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return std::fmod(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
            return 1.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
            return -std::trunc(a / b);

      }

};

}  // namespace chunked_functions
}  // namespace nico
