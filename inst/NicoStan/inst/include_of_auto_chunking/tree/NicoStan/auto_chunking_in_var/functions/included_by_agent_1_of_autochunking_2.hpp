#pragma once
//// The bodies of the densities of agent 1 of Autochunking #2 that run chunk by chunk, each in its own file, included
//// after the engine (the last include of operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/normal_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/normal_cdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/normal_lccdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/normal_lcdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/pareto_cdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/pareto_lccdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_2_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_2_log_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_2_cdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/prod.hpp>
//// (part 0 of the fixed-width removal, 25 Nov: agent 1's routes, files copied as they are from
////  /tmp/chat_d_task1/stan_functions/agent_1/overlay, proven there against real stock in its rounds 3 and 10 to 15)
#include <NicoStan/auto_chunking_in_var/functions/ordered_logistic_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_2_log_glm_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_logistic_glm_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_lpdf.hpp>
//// (open rows batch 2, 25 Nov: agent 1's routes not landed by part 0, files copied as they are from
////  /tmp/chat_d_task1/stan_functions/agent_1/overlay, each checked again against real stock in
////  /tmp/chat_d_task1/stan_functions/open_rows_check_of_batch_2)
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_2_lccdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_2_lcdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_cdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_lccdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/neg_binomial_lcdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/normal_sufficient_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multinomial_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_probit_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_prec_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_student_t_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_student_t_cholesky_lpdf.hpp>
//// (part 0, 25 Nov: the containers of the fixed-width removal, each in its own file)
#include <NicoStan/auto_chunking_in_var/functions/cumulative_sum.hpp>
#include <NicoStan/auto_chunking_in_var/functions/append_row.hpp>
#include <NicoStan/auto_chunking_in_var/functions/append_col.hpp>
#include <NicoStan/auto_chunking_in_var/functions/diag_pre_multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/diag_post_multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/columns_dot_product.hpp>
#include <NicoStan/auto_chunking_in_var/functions/columns_dot_self.hpp>
