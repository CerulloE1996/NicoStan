#pragma once
//// Agent 092 of the one worker: the routes of prim/fun qr, qr_Q, qr_R, qr_thin, qr_thin_Q (Stan's own bodies over the
//// store, Eigen's HouseholderQR steps by chunks of columns) and of rev/fun singular_values, svd (Eigen's JacobiSVD
//// steps over the store, Stan's own reverse by chunks of columns)
#include <NicoStan/auto_chunking_in_var/functions/householder_qr_in_the_store.hpp>
#include <NicoStan/auto_chunking_in_var/functions/jacobi_svd_in_the_store.hpp>
