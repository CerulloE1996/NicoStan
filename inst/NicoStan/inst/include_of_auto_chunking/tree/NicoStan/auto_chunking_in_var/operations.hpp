#pragma once
//// The auto-chunking engine, in pieces included one after the other: the same code, in the same order, as the one
//// file it was; each piece may be worked on by itself.
#include <NicoStan/auto_chunking_in_var/operations_piece_00.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_01.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_02.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_03.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_04.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_05.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_06.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_07.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_08.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_09.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_10.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_11.hpp>
#include <NicoStan/auto_chunking_in_var/operations_piece_12.hpp>
//// (the functions run chunk by chunk, each in its own file, after the engine they read)
#include <NicoStan/auto_chunking_in_var/functions/beta_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/dirichlet_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/simplex_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exp.hpp>
//// (the product of var_value matrices chunk by chunk)
#include <NicoStan/auto_chunking_in_var/functions/multiply.hpp>
//// (the left divisions, log determinants, matrix_power and multiply_lower_tri_self_transpose: not included; their
////  files stop with a named error until their design passes review)
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/atan2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lb_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ub_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lub_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/offset_multiplier_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_ordered_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sum_to_zero_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/unit_vector_constrain.hpp>
//// (each agent's function files in a list of its own, so no two write the same file)
//// (always every list: a Stan file's entry names its function, so its definition is always needed)
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_4.hpp>
//// (agents still writing: each list only in its own agent's build, or in a build of all, so one agent's half-written
////  file never breaks another's build)
#if !defined(ONLY_AGENT) || ONLY_AGENT == 5
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_5.hpp>
#endif
#if !defined(ONLY_AGENT) || ONLY_AGENT == 6
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_6.hpp>
#endif
#if !defined(ONLY_AGENT) || ONLY_AGENT == 7
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_7.hpp>
#endif
#if !defined(ONLY_AGENT) || ONLY_AGENT == 8
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_8.hpp>
#endif
//// (the four agents of the function files run on the chunk view, as in the merged tree of 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_3_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_2_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_4_of_autochunking_2.hpp>
//// (trace, on the one route)
#include <NicoStan/auto_chunking_in_var/functions/included_by_fixed_width_part_3.hpp>
//// (open rows batch 1, 25 Nov: the rearrangements (select, sort_asc, sort_desc, sub_col, sub_row, symmetrize_from_*,
////  tail, to_array_1d, to_matrix, to_row_vector, to_vector, transpose, vec_concat) and softmax, each in its own file;
////  brought into the integrated tree of 25 Nov 19:10 at the place open_rows_tree_1 has it)
#include <NicoStan/auto_chunking_in_var/functions/included_by_open_rows_batch_1.hpp>
//// (the elementwise names of agents 9 to 11: always included, as each prim/fun entry names its maths' struct)
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_9.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_10.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_11.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_12.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_13.hpp>
//// (agents 14 and 15, finished: always included, as each rev/constraint entry names its function; 15's files read
////  14's hold_a_matrix_over_two_stores_of_the_evaluation)
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_14.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_agent_15.hpp>
//// (fill and from_var_value, each in its own file; they read hold_a_matrix_over_two_stores_of_the_evaluation)
#include <NicoStan/auto_chunking_in_var/functions/included_by_fixed_width_part_1.hpp>
//// (the open rows, batch 0 of Autochunking #2, 25 Nov: the gather route (rep_vector, rep_row_vector, rep_matrix,
////  rep_array, reverse, row, segment, promote_scalar, promote_elements), each entry in its own prim/fun file;
////  brought into the integrated tree of 25 Nov 19:10 at the place open_rows_tree_0 has it)
#include <NicoStan/auto_chunking_in_var/functions/included_by_open_rows_batch_0.hpp>
//// (the one worker of Autochunking #2, 25 Nov: each agent's list of its own chunked files, so every wiring's route is
////  defined in every build; agents 003, 007, 024, 059, 900 found the routes undefined without them)
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_000.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_001.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_002.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_003.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_004.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_005.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_007.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_008.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_009.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_010.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_011.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_012.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_013.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_014.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_015.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_016.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_017.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_018.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_019.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_020.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_021.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_022.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_023.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_024.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_025.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_026.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_027.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_028.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_029.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_030.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_031.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_032.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_033.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_034.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_035.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_036.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_037.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_039.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_040.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_041.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_042.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_047.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_048.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_049.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_051.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_052.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_053.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_055.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_056.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_057.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_058.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_059.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_066.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_067.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_068.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_069.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_070.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_071.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_064.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_073.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_062.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_078.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_079.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_075.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_076.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_077.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_074.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_080.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_081.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_085.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_086.hpp>
//// (#2, 25 Nov 21:42: rev/fun/sum.hpp calls sum_by_chunks again (agent 088, 21:36), so its definition goes in every build)
#include <NicoStan/auto_chunking_in_var/functions/sum.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_090.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_091.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_089.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_087.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_092.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_088.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_101.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_102.hpp>
#include <NicoStan/auto_chunking_in_var/functions/included_by_the_one_worker_agent_103.hpp>
//// (W-ROUTES of Autochunking #2, 26 Nov: the chunked files of the rows that had only the named stop)
#include <NicoStan/auto_chunking_in_var/functions/included_by_W_ROUTES.hpp>
