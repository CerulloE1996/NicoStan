




#### ---- Paper 1's chunk search of a layout, for $sample() and BayesMVP: the one chunk search ------------------

#' Paper 1's chunk search of a layout, for $sample() and BayesMVP: the one chunk search
#'
#' The chunk search of NicoStan's $sample() and of BayesMVP, for the burn-in and for the sampling, by the one chunk
#' search of NicoStan, BayesMVP and their runners (fn_next_num_chunks_of_the_chunk_search()). From the equations'
#' N_chunks X (as given, at least one chunk per thread, at most most_num_chunks), X/2, X and 2X are timed; X the
#' fastest ends the search; X/2 or 2X the fastest goes on in that ONE direction, one count at a time, and the search
#' ends once it is slower twice in a row (two counts past the fastest); the fastest timed is taken. The threads per
#' chain are not searched: the search runs at the start's threads per chain (at most most_threads_per_chain).
#'
#' @param threads_per_chain_start,num_chunks_start The equations' layout.
#' @param fn_seconds_of_each_layout A function of a data frame of layouts (columns threads_per_chain and
#'   num_chunks) which times each of them once and returns their seconds, in the same order (the seconds
#'   compared: per burn-in iteration for the burn-in, per draw over all chains for the sampling).
#' @param most_threads_per_chain The most threads per chain (e.g. the CPUs divided by the burn-in chains).
#' @param most_num_chunks The most N_chunks (the N of the data for a model with its own chunk data, Inf for
#'   auto-chunking).
#' @param most_moves The most counts timed after X/2, X and 2X (e.g. 30), so that a search never goes on for ever.
#' @param timings_already_made Layouts timed before the search (a data frame: threads_per_chain, num_chunks and
#'   seconds), e.g. the candidates its start was chosen from, or NULL; a count of the search timed there is not
#'   timed again.
#' @param fn_another_timing_fits_in_the_budget A function without arguments that returns TRUE when one more
#'   timing of a layout fits in the seconds left for choosing the layout, or NULL (no budget). When it returns
#'   FALSE the search ends at once, with the fastest timed so far.
#' @param fraction_faster_needed_to_move,fraction_slower_within_which_a_neighbour_is_timed_again_in_the_last_round,time_the_doubling_after_a_doubling_of_num_chunks_within_the_move_threshold,time_the_doubling_of_num_chunks_first_and_the_others_only_if_it_is_not_faster,also_time_2_threads_per_chain_at_2_chunks_when_the_equations_say_no_chunking
#'   Settings of the neighbour search this function made before the one chunk search; still given by its
#'   callers, not used.
#' @return A list: threads_per_chain and num_chunks (the layout found: the fastest of the search),
#'   threads_per_chain_last_searched_from and num_chunks_last_searched_from (the last count timed),
#'   threads_per_chain_start and num_chunks_start (the search's threads per chain and X), timings (a data frame:
#'   threads_per_chain, num_chunks, mean_seconds (the mean of its timings) and n_timings, one row per layout
#'   timed, with the layouts already timed), n_timings (every timing, with those already made), every_timing_made
#'   (a data frame, one row per timing of the search in the order made: threads_per_chain, num_chunks, seconds,
#'   why_it_was_timed, and the columns of the attribute details_of_each_timing of the seconds given by
#'   fn_seconds_of_each_layout, when it gives one), n_timings_past_the_neighbours (0) and
#'   search_ended_by_the_budget.
#' @export
fn_search_threads_per_chain_and_num_chunks_by_doubling_and_halving <-  function(
        threads_per_chain_start,
        num_chunks_start,
        fn_seconds_of_each_layout,
        most_threads_per_chain,
        most_num_chunks,
        most_moves,
        fraction_faster_needed_to_move,
        timings_already_made,
        fn_another_timing_fits_in_the_budget,
        fraction_slower_within_which_a_neighbour_is_timed_again_in_the_last_round,
        time_the_doubling_after_a_doubling_of_num_chunks_within_the_move_threshold,
        time_the_doubling_of_num_chunks_first_and_the_others_only_if_it_is_not_faster,
        also_time_2_threads_per_chain_at_2_chunks_when_the_equations_say_no_chunking
) {
        ##
        ## ---- the threads per chain of the search (the start's, within the CPUs) and X (the equations' N_chunks as
        ##      given, at least one chunk per thread, at most most_num_chunks); X/2, X and 2X within those bounds:
        ##
        threads_per_chain <-  min(most_threads_per_chain, max(1, threads_per_chain_start))
        X <-  min(most_num_chunks, max(threads_per_chain, num_chunks_start))
        first_num_chunks <-  sort(unique(c(floor(X / 2), X, 2 * X)))
        first_num_chunks <-  first_num_chunks[(first_num_chunks >= threads_per_chain) &
                                              (first_num_chunks <= most_num_chunks)]
        ##
        ## ---- every timing of every layout timed, by the name of the layout, and every timing of the search in
        ##      the order made:
        ##
        fn_name_of_layout <-  function(threads_per_chain,
                                       num_chunks) paste0(threads_per_chain, "_threads_x_", num_chunks, "_chunks")
        record_of_the_search <-  list2env(list( seconds_of_each_layout_timed  = list(),
                                                n_timings                     = 0,
                                                every_timing_made             = list(),
                                                budget_spent                  = FALSE))
        if (!is.null(timings_already_made)) {
              for (index in seq_len(nrow(timings_already_made))) {
                    name <-  fn_name_of_layout(timings_already_made$threads_per_chain[index],
                                               timings_already_made$num_chunks[index])
                    record_of_the_search$seconds_of_each_layout_timed[[name]] <-
                          c(record_of_the_search$seconds_of_each_layout_timed[[name]],
                            timings_already_made$seconds[index])
              }
              record_of_the_search$n_timings <-  nrow(timings_already_made)
        }
        fn_is_timed <-  function(num_chunks) {

              name <-  fn_name_of_layout(threads_per_chain, num_chunks)
              return(!is.null(record_of_the_search$seconds_of_each_layout_timed[[name]]))

        }
        fn_mean_seconds <-  function(num_chunks) {

              name <-  fn_name_of_layout(threads_per_chain, num_chunks)
              return(mean(record_of_the_search$seconds_of_each_layout_timed[[name]]))

        }
        ## (one count of the search, given to fn_seconds_of_each_layout only when one more timing fits in the budget)
        fn_one_count_of_the_search <-  function(num_chunks,
                                                why_it_was_timed) {

              if (!is.null(fn_another_timing_fits_in_the_budget) && !isTRUE(fn_another_timing_fits_in_the_budget())) {
                    record_of_the_search$budget_spent <-  TRUE
                    return(value_not_printed <- NULL)
              }
              seconds <-  fn_seconds_of_each_layout(data.frame( threads_per_chain  = threads_per_chain,
                                                                num_chunks         = num_chunks))
              name <-  fn_name_of_layout(threads_per_chain, num_chunks)
              record_of_the_search$seconds_of_each_layout_timed[[name]] <-
                    c(record_of_the_search$seconds_of_each_layout_timed[[name]], seconds[1])
              record_of_the_search$n_timings <-  record_of_the_search$n_timings + 1
              row <-  data.frame( order_of_the_timing  = length(record_of_the_search$every_timing_made) + 1,
                                  threads_per_chain    = threads_per_chain,
                                  num_chunks           = num_chunks,
                                  seconds              = seconds[1],
                                  why_it_was_timed     = why_it_was_timed)
              details <-  attr(seconds, "details_of_each_timing")
              if (is.data.frame(details) && (nrow(details) >= 1)) row <-  cbind(row, details[1, , drop = FALSE])
              record_of_the_search$every_timing_made[[length(record_of_the_search$every_timing_made) + 1]] <-  row
              return(value_not_printed <- NULL)

        }
        ##
        ## ---- the search: X/2, X and 2X, then one count after another from the one chunk search, until it ends:
        ##
        for (num_chunks in first_num_chunks) {
              if (!fn_is_timed(num_chunks)) fn_one_count_of_the_search(num_chunks = num_chunks, why_it_was_timed = "X/2, X and 2X")
              if (record_of_the_search$budget_spent) break
        }
        counts_of_the_search <-  Filter(f = fn_is_timed, x = first_num_chunks)
        if (length(counts_of_the_search) == 0) stop("no layout of the chunk search could be timed within the budget")
        n_moves <-  0
        while (!record_of_the_search$budget_spent && (n_moves < most_moves)) {

              next_count <-  fn_next_num_chunks_of_the_chunk_search(
                                   num_chunks_timed                  = counts_of_the_search,
                                   seconds_of_each_num_chunks_timed  = unlist(sapply(X = counts_of_the_search,
                                                                                     FUN = fn_mean_seconds)),
                                   first_num_chunks                  = first_num_chunks,
                                   fewest_num_chunks                 = threads_per_chain,
                                   most_num_chunks                   = most_num_chunks)
              if (is.na(next_count)) break
              fn_one_count_of_the_search(num_chunks = next_count, why_it_was_timed = "the next count of the one chunk search")
              if (!fn_is_timed(next_count)) break
              counts_of_the_search <-  c(counts_of_the_search, next_count)
              n_moves <-  n_moves + 1

        }
        ##
        ## ---- the layout found: the fastest count of the search, by the means of its timings:
        ##
        seconds_of_the_search <-  unlist(sapply(X = counts_of_the_search, FUN = fn_mean_seconds))
        num_chunks_found <-  counts_of_the_search[which.min(seconds_of_the_search)]
        ##
        ## ---- every layout timed, with the mean of its timings:
        ##
        names_timed <-  names(record_of_the_search$seconds_of_each_layout_timed)
        timings <-  data.frame(
              threads_per_chain  = as.numeric(sub("_threads_x_.*$", "", names_timed)),
              num_chunks         = as.numeric(sub("^.*_threads_x_([0-9.e+]+)_chunks$", "\\1", names_timed)),
              mean_seconds       = unlist(sapply(X = record_of_the_search$seconds_of_each_layout_timed, FUN = mean)),
              n_timings          = unlist(sapply(X = record_of_the_search$seconds_of_each_layout_timed, FUN = length)))
        timings <-  timings[order(timings$threads_per_chain, timings$num_chunks), , drop = FALSE]
        rownames(timings) <-  NULL
        every_timing_made_table <-  NULL
        if (length(record_of_the_search$every_timing_made) > 0) {
              every_timing_made_table <-  do.call(rbind, record_of_the_search$every_timing_made)
              rownames(every_timing_made_table) <-  NULL
        }
        return(list( threads_per_chain                       = threads_per_chain,
                     num_chunks                              = num_chunks_found,
                     threads_per_chain_last_searched_from    = threads_per_chain,
                     num_chunks_last_searched_from           = utils::tail(counts_of_the_search, 1),
                     threads_per_chain_start                 = threads_per_chain,
                     num_chunks_start                        = X,
                     timings                                 = timings,
                     n_timings                               = record_of_the_search$n_timings,
                     every_timing_made                       = every_timing_made_table,
                     n_timings_past_the_neighbours           = 0,
                     search_ended_by_the_budget              = record_of_the_search$budget_spent))

}




















