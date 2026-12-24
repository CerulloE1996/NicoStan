##
## ==== R_fn_check_the_value_and_every_derivative_of_an_auto_chunked_library.R ===================================
##
## ---- The check mode of the E5_DEBUG runner: the value and EVERY derivative of an auto-chunked library, with
##      auto-chunking off (one chunk, Stan's own result) against auto-chunking on at 2, 4, 8, 16, 32 and 64
##      pieces, each twice (the second call reuses what the first made), plus the memory of each call
##      (allocations after the first gradient, container bytes outside a piece) -
##
## Nothing is timed here. The library is the one the runner times, called through the same C entry points as the
## sampler's gradient call (R_fn_seconds_per_lp_grad_call_and_L_and_N_iter_of_each_timed_call.R :155-208):
##   nicostan_bs_log_density_gradient_with_the_nuisance_block_R        a library in NicoStan's nuisance-block form;
##   nicostan_bs_log_density_gradient_with_the_nuisance_block_first_R  an auto-chunked library whose held blocks are
##                                                                      its first unconstrained values (auto-chunking on);
##   bs_log_density_gradient_R                                          any other call;
## the sampler's own setter of the chunks, R_fn_set_N_and_N_chunks_of_auto_chunking() (R_fn_auto_chunking_overlay_of_
## Stan_Math.R :983-1022: the bytes of one chunk, then nico_chunked_var_set(N, N_chunks)); and the switches and counts
## the library exports:
##   nicostan_set_auto_chunking(int*)                                  0 = off, 1 = on;
##   nicostan_last_piece_counts(double*, double*)                      fewest and most pieces of the last call;
##   nicostan_recycled_allocations_after_the_first_gradient(long*, long*);
##   nicostan_container_bytes_outside_a_piece(double*, double*).
## The pieces come from bytes, as in the sampler: at k pieces the bytes of one chunk are the measured memory of one
## gradient of this model and data (M_bytes_per_chain) over k, and N_chunks is k. A call the library stops (a named
## stop) is a row with its message, never a silent pass. A row passes when the value's relative difference is at
## most value_tolerance (1e-6, STANDING_SPECS:77), every derivative's is at most gradient_tolerance (1e-4,
## STANDING_SPECS:74), no allocation was made after the first gradient and no container byte lay outside a piece.
##
##
#' The value and every derivative of an auto-chunked library against auto-chunking off, at 2 to 64 pieces
#'
#' @param model_so_file The auto-chunked BridgeStan library (.so), the one the runner times.
#' @param JSON_text_of_Stan_data The Stan data as JSON text.
#' @param bytes_of_one_gradient The measured memory of one gradient of this model and data (M_bytes_per_chain).
#' @param N_of_the_model The model's N (the data's N), given with each N_chunks, as the sampler gives it.
#' @param numbers_of_pieces The piece counts (powers of 2 only, 2 or more).
#' With the optional check_one_chunk setting, the engine also runs on one chunk after the separate off reference.
#' @param value_tolerance The largest relative difference of the value that passes.
#' @param gradient_tolerance The largest relative difference of a derivative that passes.
#' @param propto,jacobian As in NicoStan's sampler.
#' @param seed The seed of the model's construction and of the point.
#' @param max_stops_listed A library built to list its stops (NICOSTAN_CHECK_LISTS_EVERY_STOP) fires each stop once and
#'   then goes on as stock; the same gradient is run again until it passes or a stop comes back, at most this many
#'   stops in all. Every stop seen is in stop_message, joined by " || ".
#' @param n_nuisance_of_a_regular_library The held values of an auto-chunked library taken first in its gradient call
#'   (fn_n_nuisance_of_a_regular_library_of_auto_chunking_or_0), 0 for none.
#' @param n_nuisance_owned_by_NicoStan The nuisance values NicoStan holds for a library in its nuisance-block form, 0
#'   for none.
#' @param stock_so_file Path to a genuine stock BridgeStan library (.so), or "" / NULL when none is supplied; when
#'   the reference call (auto-chunking off) fails, evaluates the exact same theta, JSON data, propto, jacobian, and
#'   seed on the genuine stock library to distinguish a model/point rejection from an auto-chunking-off bug.
#' @param stock_stan_file Path to the Stan model source file for stock_so_file (or "" / NULL); used to refuse a stock
#'   library older than its Stan source and report stock_library_older_than_its_stan_file in the stop message.
#' @param theta Numeric vector of sampling initial unconstrained parameter values (length
#'   n_unconstrained_parameters + n_nuisance_owned_by_NicoStan, all finite, nuisance first) from the E5_DEBUG runner;
#'   seed is used for BridgeStan model construction only.
#' @return A data.frame, one row per call: library, pieces_asked, run, value_relative_difference,
#'   worst_gradient_relative_difference, worst_relative_difference, fewest_pieces, most_pieces,
#'   allocations_after_the_first_gradient, big_allocations_after_the_first_gradient, container_bytes_outside_a_piece,
#'   most_container_bytes_outside_a_piece, stop_message, pass.
#' @noRd
fn_check_the_value_and_every_derivative_of_an_auto_chunked_library <-  function( model_so_file,
                                                                                  JSON_text_of_Stan_data,
                                                                                  bytes_of_one_gradient,
                                                                                  N_of_the_model,
                                                                                  numbers_of_pieces,
                                                                                  value_tolerance,
                                                                                  gradient_tolerance,
                                                                                  propto,
                                                                                  jacobian,
                                                                                  seed,
                                                                                  theta,
                                                                                  max_stops_listed,
                                                                                  n_nuisance_of_a_regular_library,
                                                                                  n_nuisance_owned_by_NicoStan,
                                                                                  stock_so_file,
                                                                                  stock_stan_file
) {

        if (!all(numbers_of_pieces >= 2)) stop("all(numbers_of_pieces >= 2) is not TRUE")
        if (!all(log2(numbers_of_pieces) == round(log2(numbers_of_pieces)))) stop("all(log2(numbers_of_pieces) == round(log2(numbers_of_pieces))) is not TRUE")
        if (!(length(bytes_of_one_gradient) == 1L && is.finite(bytes_of_one_gradient) && bytes_of_one_gradient > 0)) {
              stop("bytes_of_one_gradient must be one positive finite number")
        }
        if (!(length(N_of_the_model) == 1L && is.finite(N_of_the_model) && N_of_the_model >= 0 &&
              N_of_the_model == round(N_of_the_model))) {
              stop("N_of_the_model must be one finite whole number, 0 or more")
        }
        if (!(length(value_tolerance) == 1L && is.finite(value_tolerance) && value_tolerance > 0)) stop("value_tolerance must be one positive number")
        if (!(length(gradient_tolerance) == 1L && is.finite(gradient_tolerance) && gradient_tolerance > 0)) stop("gradient_tolerance must be one positive number")
        if (!(length(max_stops_listed) == 1L && is.finite(max_stops_listed) && max_stops_listed >= 1)) stop("max_stops_listed must be 1 or more")
        for (n_held in list(n_nuisance_of_a_regular_library, n_nuisance_owned_by_NicoStan)) {
              if (!(length(n_held) == 1L && is.finite(n_held) && n_held >= 0 && n_held == round(n_held))) {
                    stop("n_nuisance_of_a_regular_library and n_nuisance_owned_by_NicoStan must each be one whole number, 0 or more")
              }
        }
        if (n_nuisance_of_a_regular_library > 0 && n_nuisance_owned_by_NicoStan > 0) {
              stop("a library is either in NicoStan's nuisance-block form or holds its blocks first, not both")
        }
        model_so_file <-  normalizePath(model_so_file, mustWork = TRUE)
        library_name <-  tools::file_path_sans_ext(basename(model_so_file))
        ## (the engine also ON at one chunk, first, before the counts asked: with the check_one_chunk option, or for a model
        ##  named, whole name, in messages_between_the_chats/models_checked_with_the_engine_on_at_one_chunk.txt; its rows
        ##  go to their own file and are not returned)
        file_of_the_models_at_one_chunk <-  file.path(dirname(path.expand("~/Documents/Work/PhD_work")),
                                                      "messages_between_the_chats",
                                                      "models_checked_with_the_engine_on_at_one_chunk.txt")
        models_at_one_chunk <-  c()
        if (file.exists(file_of_the_models_at_one_chunk)) {
              models_at_one_chunk <-  readLines(file_of_the_models_at_one_chunk, warn = FALSE)
        }
        check_at_one_chunk <-  isTRUE(getOption("NicoStan.check_one_chunk"))
        for (model_at_one_chunk in models_at_one_chunk) {
              if (nchar(model_at_one_chunk) > 0 &&
                  substr(library_name, 1, nchar(model_at_one_chunk) + 1) == paste0(model_at_one_chunk, "_")) {
                    check_at_one_chunk <-  TRUE
              }
        }
        if (check_at_one_chunk) numbers_of_pieces <-  c(1L, numbers_of_pieces)
        ## (loaded, unless it is loaded already, by the package's own check of its symbols, ABI version and thread-local tape)
        R_fn_verify_auto_chunking_library_abi(model_so_file = model_so_file, expected_abi_version = 2L)
        symbols_needed <-  c("nicostan_set_auto_chunking", "nicostan_set_chunk_budget_bytes", "nico_chunked_var_set")
        if (n_nuisance_of_a_regular_library > 0) {
              symbols_needed <-  c(symbols_needed, "nicostan_bs_log_density_gradient_with_the_nuisance_block_first_R")
        }
        if (n_nuisance_owned_by_NicoStan > 0) {
              symbols_needed <-  c(symbols_needed, "nicostan_bs_log_density_gradient_with_the_nuisance_block_R")
        }
        for (symbol in symbols_needed) {
              if (!is.loaded(symbol, PACKAGE = library_name)) {
                    stop(paste0("The library ", library_name, " has no ", symbol, ": it is not an auto-chunked ",
                                "library of this form, so it cannot be checked."))
              }
        }
        ## (every call of this library's routines goes through fn_call_C, never a direct call of R.s C interface: the package's
        ##  build registers every routine its R code names in such a call as its OWN routine, and these belong to
        ##  the checked BridgeStan library, not to NicoStan)
        fn_call_C <-  get(".C", envir = baseenv(), mode = "function")
        ## (the sampler's own setter of the bytes of one chunk and of N and N_chunks, from NicoStan, never a copy)
        R_fn_set_N_and_N_chunks_of_auto_chunking <-  get("R_fn_set_N_and_N_chunks_of_auto_chunking",
                                                         envir = getNamespace("NicoStan"))
        ##
        ## ---- the model, constructed with the data:
        ##
        construction <-  fn_call_C( "bs_model_construct_R",
                             as.character(JSON_text_of_Stan_data),
                             as.integer(seed),
                             ptr_out  = raw(8),
                             err_msg  = as.character(""),
                             err_ptr  = raw(8),
                             PACKAGE  = library_name)
        if (all(construction$ptr_out == 0)) {
              stop(paste0("BridgeStan could not construct the model ", library_name, ": ", construction$err_msg))
        }
        model_pointer <-  construction$ptr_out
        n_unconstrained_parameters <-  fn_call_C( "bs_param_unc_num_R",
                                           as.raw(model_pointer),
                                           num      = as.integer(0),
                                           PACKAGE  = library_name)$num
        ##
        ## ---- one call of the log density and every derivative, through the entry the sampler uses
        ##      (R_fn_seconds_per_lp_grad_call_and_L_and_N_iter_of_each_timed_call.R :155-208); the gradient
        ##      returned is the whole one, the nuisance block's first; and the library's own switches and counts:
        ##
        fn_value_and_every_derivative <-  function(theta,
                                                   auto_chunking_on) {

              if (n_nuisance_owned_by_NicoStan > 0) {
                    nuisance <-  seq_len(n_nuisance_owned_by_NicoStan)
                    out <-  fn_call_C( "nicostan_bs_log_density_gradient_with_the_nuisance_block_R",
                                       as.raw(model_pointer),
                                       as.integer(propto),
                                       as.integer(jacobian),
                                       as.double(theta[-nuisance]),
                                       as.double(theta[nuisance]),
                                       nuisance_gradient  = double(n_nuisance_owned_by_NicoStan),
                                       as.integer(n_nuisance_owned_by_NicoStan),
                                       val                = double(1),
                                       gradient           = double(n_unconstrained_parameters),
                                       return_code        = as.integer(0),
                                       err_msg            = as.character(""),
                                       err_ptr            = raw(8),
                                       NAOK               = TRUE,
                                       PACKAGE            = library_name)
                    return(list(val          = out$val,
                                gradient     = c(out$nuisance_gradient, out$gradient),
                                return_code  = out$return_code,
                                err_msg      = out$err_msg))
              }
              if (auto_chunking_on && n_nuisance_of_a_regular_library > 0) {
                    out <-  fn_call_C( "nicostan_bs_log_density_gradient_with_the_nuisance_block_first_R",
                                       as.raw(model_pointer),
                                       as.integer(propto),
                                       as.integer(jacobian),
                                       as.double(theta),
                                       as.integer(n_nuisance_of_a_regular_library),
                                       val          = double(1),
                                       gradient     = double(n_unconstrained_parameters),
                                       return_code  = as.integer(0),
                                       err_msg      = as.character(""),
                                       err_ptr      = raw(8),
                                       NAOK         = TRUE,
                                       PACKAGE      = library_name)
                    return(list(val = out$val, gradient = out$gradient, return_code = out$return_code, err_msg = out$err_msg))
              }
              out <-  fn_call_C( "bs_log_density_gradient_R",
                                 as.raw(model_pointer),
                                 as.logical(propto),
                                 as.logical(jacobian),
                                 as.double(theta),
                                 val          = double(1),
                                 gradient     = double(n_unconstrained_parameters),
                                 return_code  = as.integer(0),
                                 err_msg      = as.character(""),
                                 err_ptr      = raw(8),
                                 NAOK         = TRUE,
                                 PACKAGE      = library_name)
              return(list(val = out$val, gradient = out$gradient, return_code = out$return_code, err_msg = out$err_msg))

        }
        fn_switch_auto_chunking <-  function(on) {
              value_not_printed <- fn_call_C("nicostan_set_auto_chunking", as.integer(on), PACKAGE = library_name)
        }
        fn_two_doubles_if_exported <-  function(symbol) {
              if (!is.loaded(symbol, PACKAGE = library_name)) return(c(NA_real_, NA_real_))
              out <-  fn_call_C(symbol, first = double(1), second = double(1), PACKAGE = library_name)
              return(c(out$first, out$second))
        }
        fn_two_longs_if_exported <-  function(symbol) {
              ## (two C longs of 8 bytes each: passed as raw bytes, never as R integers of 4 bytes)
              if (!is.loaded(symbol, PACKAGE = library_name)) return(c(NA_real_, NA_real_))
              out <-  fn_call_C(symbol, first = raw(8), second = raw(8), PACKAGE = library_name)
              return(c(readBin(out$first, what = "integer", size = 8, n = 1, endian = .Platform$endian),
                       readBin(out$second, what = "integer", size = 8, n = 1, endian = .Platform$endian)))
        }
        ##
        ## ---- the point: the sampling initial values passed directly from E5_DEBUG (nuisance first, no random redraw):
        ##
        if (!is.numeric(theta) || !is.null(dim(theta)) || any(!is.finite(theta)) ||
            length(theta) != n_unconstrained_parameters + n_nuisance_owned_by_NicoStan) {
              tryCatch(fn_call_C("bs_model_destruct_R", as.raw(model_pointer), PACKAGE = library_name),
                       error = function(e) NULL)
              stop("The sampling initial values do not match the unconstrained parameters.", call. = FALSE)
        }
        theta <-  as.double(theta)
        ##
        ## ---- the reference: one chunk, auto-chunking off, Stan's own value and every derivative (the switch after
        ##      the setter, as nico_chunked_var_set turns auto-chunking on):
        ##
        R_fn_set_N_and_N_chunks_of_auto_chunking(model_so_file       = model_so_file,
                                                 N                   = N_of_the_model,
                                                 N_chunks            = 1L,
                                                 bytes_of_one_chunk  = Inf)
        fn_switch_auto_chunking(0L)
        reference <-  fn_value_and_every_derivative(theta, auto_chunking_on = FALSE)
        reference_ok <-  reference$return_code == 0 && is.finite(reference$val) &&
                         length(reference$gradient) == length(theta) && all(is.finite(reference$gradient))
        if (!reference_ok) {
              if (reference$return_code == 0) {
                    reference$err_msg <-  paste0("Invalid reference: value=", reference$val,
                                                 ", gradient length=", length(reference$gradient),
                                                 ", expected=", length(theta), ", nonfinite coordinates=",
                                                 paste(which(!is.finite(reference$gradient)), collapse = ","))
                    message(reference$err_msg)
              }
              names_of_chunked <-  tryCatch(
                    strsplit(fn_call_C("bs_param_unc_names_R",
                                       as.raw(model_pointer),
                                       names_out  = as.character(""),
                                       PACKAGE    = library_name)$names_out, ",")[[1]],
                    error = function(e) character(0)
              )
              tryCatch(fn_call_C("bs_model_destruct_R", as.raw(model_pointer), PACKAGE = library_name),
                       error = function(e) NULL)
              stock_diagnosis <-  ""
              if (!missing(stock_so_file) && !is.null(stock_so_file) && length(stock_so_file) == 1L && !is.na(stock_so_file) &&
                  is.character(stock_so_file) && nchar(stock_so_file) > 0L) {
                    if (!file.exists(stock_so_file)) {
                          stock_diagnosis <-  paste0(" [stock_library_missing: ", stock_so_file, "]")
                    } else if (!missing(stock_stan_file) && !is.null(stock_stan_file) && length(stock_stan_file) == 1L &&
                               !is.na(stock_stan_file) && is.character(stock_stan_file) && nchar(stock_stan_file) > 0L &&
                               file.exists(stock_stan_file) &&
                               file.info(stock_so_file)$mtime < file.info(stock_stan_file)$mtime) {
                          stock_diagnosis <-  paste0(" [stock_library_older_than_its_stan_file: ", stock_so_file,
                                                     " (", format(file.info(stock_so_file)$mtime), ") < ",
                                                     stock_stan_file, " (", format(file.info(stock_stan_file)$mtime), ")]")
                    } else {
                          stock_ptr <-  NULL
                          stock_library_name <-  ""
                          stock_diagnosis <-  tryCatch({
                                stock_path <-  normalizePath(stock_so_file, mustWork = TRUE)
                                stock_library_name <-  tools::file_path_sans_ext(basename(stock_path))
                                loaded_dlls <-  getLoadedDLLs()
                                if (!(stock_library_name %in% names(loaded_dlls))) {
                                      dyn.load(stock_path)
                                      loaded_dlls <-  getLoadedDLLs()
                                }
                                loaded_path <-  if (stock_library_name %in% names(loaded_dlls)) {
                                      normalizePath(loaded_dlls[[stock_library_name]][["path"]], mustWork = FALSE)
                                } else {
                                      ""
                                }
                                if (!identical(loaded_path, stock_path)) {
                                      paste0(" [stock_so_file DLL path mismatch: loaded ", loaded_path,
                                             " != expected ", stock_path, "]")
                                } else if (is.loaded("nicostan_set_auto_chunking", PACKAGE = stock_library_name)) {
                                      paste0(" [stock_so_file ", stock_library_name,
                                             " exports nicostan_set_auto_chunking and is not genuine stock]")
                                } else {
                                      stock_construction <-  fn_call_C("bs_model_construct_R",
                                                                       as.character(JSON_text_of_Stan_data),
                                                                       as.integer(seed),
                                                                       ptr_out  = raw(8),
                                                                       err_msg  = as.character(""),
                                                                       err_ptr  = raw(8),
                                                                       PACKAGE  = stock_library_name)
                                      if (all(stock_construction$ptr_out == 0)
                                          && length(stock_construction$err_msg) == 1L
                                          && !is.na(stock_construction$err_msg)
                                          && nchar(stock_construction$err_msg) > 0L
                                          && any(stock_construction$err_ptr != 0)) {
                                            tryCatch(fn_call_C("bs_free_error_msg_R", as.raw(stock_construction$err_ptr),
                                                               PACKAGE = stock_library_name),
                                                     error = function(e) NULL)
                                      }
                                      if (all(stock_construction$ptr_out == 0)) {
                                            paste0(" [stock ", stock_library_name,
                                                   " construct failed: ", stock_construction$err_msg, "]")
                                      } else {
                                            stock_ptr <-  stock_construction$ptr_out
                                            names_of_stock <-  strsplit(fn_call_C("bs_param_unc_names_R",
                                                                                  as.raw(stock_ptr),
                                                                                  names_out  = as.character(""),
                                                                                  PACKAGE    = stock_library_name)$names_out, ",")[[1]]
                                            idx_in_chunked <-  match(names_of_stock, names_of_chunked)
                                            mapping_ok <-  (length(names_of_chunked) == length(theta)) &&
                                                           (length(names_of_stock) == length(theta)) &&
                                                           (anyDuplicated(names_of_chunked) == 0L) &&
                                                           (anyDuplicated(names_of_stock) == 0L) &&
                                                           all(!is.na(idx_in_chunked))
                                            if (!mapping_ok) {
                                                  paste0(" [stock ", stock_library_name,
                                                         " coordinate-name mapping incomplete: chunked=",
                                                         length(names_of_chunked), ", stock=", length(names_of_stock),
                                                         ", theta=", length(theta), "]")
                                            } else {
                                                  theta_for_stock <-  as.double(theta[idx_in_chunked])
                                                  stock_out <-  fn_call_C("bs_log_density_gradient_R",
                                                                          as.raw(stock_ptr),
                                                                          as.logical(propto),
                                                                          as.logical(jacobian),
                                                                          theta_for_stock,
                                                                          val          = double(1),
                                                                          gradient     = double(length(names_of_stock)),
                                                                          return_code  = as.integer(0),
                                                                          err_msg      = as.character(""),
                                                                          err_ptr      = raw(8),
                                                                          NAOK         = TRUE,
                                                                          PACKAGE      = stock_library_name)
                                                  if (stock_out$return_code != 0
                                                      && length(stock_out$err_msg) == 1L
                                                      && !is.na(stock_out$err_msg)
                                                      && nchar(stock_out$err_msg) > 0L
                                                      && any(stock_out$err_ptr != 0)) {
                                                        tryCatch(fn_call_C("bs_free_error_msg_R", as.raw(stock_out$err_ptr),
                                                                           PACKAGE = stock_library_name),
                                                                 error = function(e) NULL)
                                                  }
                                                  if (stock_out$return_code == 0 && is.finite(stock_out$val) && all(is.finite(stock_out$gradient))) {
                                                        max_grad <-  if (length(stock_out$gradient) == 0L) 0 else max(abs(stock_out$gradient))
                                                        paste0(" [stock ", stock_library_name,
                                                               " returned finite val=", format(stock_out$val, digits = 12),
                                                               " and all finite gradients (max_abs_grad=",
                                                               format(max_grad, digits = 6), ") on the exact same named point]")
                                                  } else if (stock_out$return_code == 0) {
                                                        paste0(" [stock ", stock_library_name,
                                                               " returned return_code=0 with non-finite val or gradient on the same named point]")
                                                  } else {
                                                        paste0(" [stock ", stock_library_name,
                                                               " returned return_code=", stock_out$return_code,
                                                               " on the same named point: ", stock_out$err_msg, "]")
                                                  }
                                            }
                                      }
                                }
                          }, error = function(e) {
                                paste0(" [stock diagnostic error: ", conditionMessage(e), "]")
                          })
                          if (!is.null(stock_ptr) && nchar(stock_library_name) > 0L) {
                                tryCatch(fn_call_C("bs_model_destruct_R", as.raw(stock_ptr), PACKAGE = stock_library_name),
                                         error = function(e) NULL)
                          }
                    }
              }
              if (nchar(stock_diagnosis) > 0L) {
                    message(stock_diagnosis)
              }
              stop(paste0("The reference call (auto-chunking off) of ", library_name, " failed: ",
                          reference$err_msg, stock_diagnosis))
        }
        ##
        ## ---- auto-chunking on, at each number of pieces, twice: the bytes of one chunk and N_chunks = pieces, by the
        ##      sampler's own setter:
        ##
        rows <-  list()
        message("E5_DEBUG check: pid=", Sys.getpid(), " N=", N_of_the_model,
                " gradients=1 pieces=1 run=0")
        for (pieces_asked in numbers_of_pieces) {
              R_fn_set_N_and_N_chunks_of_auto_chunking(model_so_file       = model_so_file,
                                                       N                   = N_of_the_model,
                                                       N_chunks            = pieces_asked,
                                                       bytes_of_one_chunk  = bytes_of_one_gradient / pieces_asked)
              fn_switch_auto_chunking(1L)
              if (pieces_asked == 1L) {
                    message("E5_DEBUG check: auto-chunking on, one chunk, N=", N_of_the_model,
                            ", bytes_of_one_chunk=", bytes_of_one_gradient)
              }
              for (run in 1:2) {
                    call <-  fn_value_and_every_derivative(theta, auto_chunking_on = TRUE)
                    ## (a library built to list its stops fires each stop once and then goes on as stock, so the same
                    ##  gradient is run again until it passes, a stop comes back a second time, or max_stops_listed
                    ##  stops are listed: one run lists them all)
                    stop_messages <-  character(0)
                    while (call$return_code != 0 && !(call$err_msg %in% stop_messages)) {
                          stop_messages <-  c(stop_messages, call$err_msg)
                          if (length(stop_messages) >= max_stops_listed) break
                          call <-  fn_value_and_every_derivative(theta, auto_chunking_on = TRUE)
                    }
                    stop_message <-  paste(stop_messages, collapse = " || ")
                    value_relative_difference <-  NA_real_
                    worst_gradient_relative_difference <-  NA_real_
                    if (call$return_code == 0 && length(call$gradient) == length(reference$gradient)) {
                          value_relative_difference <-  abs(call$val - reference$val) / max(1, abs(reference$val))
                          worst_gradient_relative_difference <-  if (length(reference$gradient) == 0) 0 else
                                max(abs(call$gradient - reference$gradient) / pmax(1, abs(reference$gradient)))
                    }
                    worst <-  max(value_relative_difference, worst_gradient_relative_difference)
                    piece_counts <-  fn_two_doubles_if_exported("nicostan_last_piece_counts")
                    allocations <-  fn_two_longs_if_exported("nicostan_recycled_allocations_after_the_first_gradient")
                    bytes_outside <-  fn_two_doubles_if_exported("nicostan_container_bytes_outside_a_piece")
                    pass <-  (length(stop_messages) == 0) && (call$return_code == 0) &&
                             is.finite(value_relative_difference) && (value_relative_difference <= value_tolerance) &&
                             is.finite(worst_gradient_relative_difference) &&
                             (worst_gradient_relative_difference <= gradient_tolerance) &&
                             (is.na(allocations[1]) || allocations[1] <= 0) &&
                             (is.na(bytes_outside[1]) || bytes_outside[1] <= 0)
                    if (!pass) {
                          bad_coords <-  "none"
                          if (call$return_code == 0 && length(call$gradient) == length(reference$gradient) && length(reference$gradient) > 0) {
                                rel_g <-  abs(call$gradient - reference$gradient) / pmax(1, abs(reference$gradient))
                                bad_idx <-  which(!is.finite(rel_g) | rel_g > gradient_tolerance)
                                if (length(bad_idx) > 0) {
                                      bad_coords <-  paste(sprintf("%d:%.6g/%.6g(rel=%.3g)",
                                                                   bad_idx,
                                                                   call$gradient[bad_idx],
                                                                   reference$gradient[bad_idx],
                                                                   rel_g[bad_idx]),
                                                           collapse = ",")
                                }
                          }
                          message(sprintf("E5_DEBUG check failed: library=%s pieces=%s run=%s stop=%s val_rel=%s worst_grad_rel=%s coords=%s",
                                          library_name,
                                          as.character(pieces_asked),
                                          as.character(run),
                                          stop_message,
                                          format(value_relative_difference, digits = 6),
                                          format(worst_gradient_relative_difference, digits = 6),
                                          bad_coords))
                    }
                    rows[[length(rows) + 1]] <-  data.frame(
                          library                                     = library_name,
                          pieces_asked                                = pieces_asked,
                          run                                         = run,
                          value_relative_difference                   = value_relative_difference,
                          worst_gradient_relative_difference          = worst_gradient_relative_difference,
                          worst_relative_difference                   = worst,
                          fewest_pieces                               = piece_counts[1],
                          most_pieces                                 = piece_counts[2],
                          allocations_after_the_first_gradient        = allocations[1],
                          big_allocations_after_the_first_gradient    = allocations[2],
                          container_bytes_outside_a_piece             = bytes_outside[1],
                          most_container_bytes_outside_a_piece        = bytes_outside[2],
                          stop_message                                = stop_message,
                          pass                                        = pass,
                          stringsAsFactors                            = FALSE)
                    message("E5_DEBUG check: pid=", Sys.getpid(), " N=", N_of_the_model,
                            " gradients=", length(rows) + 1L, " pieces=", pieces_asked, " run=", run)
              }
              ## (the two records at one chunk written as soon as they are made, so a stop at a later count keeps them)
              if (pieces_asked == 1L) {
                    rows_at_one_chunk <-  do.call(rbind, rows[(length(rows) - 1):length(rows)])
                    utils::write.csv(rows_at_one_chunk,
                                     file.path(getwd(), paste0("check_with_the_engine_on_at_one_chunk_of_", library_name, ".csv")),
                                     row.names = FALSE)
                    for (i in 1:2) {
                          message(sprintf("E5_DEBUG check, engine on at one chunk: library=%s run=%s val_rel=%s worst_grad_rel=%s stop=%s pass=%s",
                                          library_name,
                                          as.character(rows_at_one_chunk$run[i]),
                                          format(rows_at_one_chunk$value_relative_difference[i], digits = 6),
                                          format(rows_at_one_chunk$worst_gradient_relative_difference[i], digits = 6),
                                          rows_at_one_chunk$stop_message[i],
                                          as.character(rows_at_one_chunk$pass[i])))
                    }
              }
        }
        ##
        ## ---- the library left at one chunk (bytes Inf, not set) with auto-chunking off, so the next N's reference call
        ##      in the same R process never runs at this call's chunks, and the model freed:
        ##
        R_fn_set_N_and_N_chunks_of_auto_chunking(model_so_file       = model_so_file,
                                                 N                   = N_of_the_model,
                                                 N_chunks            = 1L,
                                                 bytes_of_one_chunk  = Inf)
        fn_switch_auto_chunking(0L)
        fn_call_C("bs_model_destruct_R", as.raw(model_pointer), PACKAGE = library_name)
        ## (the rows at one chunk are in their own file; the rows of the counts asked are returned)
        rows <-  do.call(rbind, rows)
        return(rows[rows$pieces_asked != 1L, , drop = FALSE])

}
