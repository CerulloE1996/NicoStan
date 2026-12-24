
  
  
#' get_BayesMVP_Stan_paths
#' @export
get_BayesMVP_Stan_paths <- function() {
  
      Sys.setenv(STAN_THREADS = "true")
      
      # Get package directory paths
      pkg_dir <- system.file(package = "NicoStan")
      data_dir <- file.path(pkg_dir, "stan_data")  # directory to store data inc. JSON data files
      stan_dir <- file.path(pkg_dir, "stan_models")
      ##
      # print(paste("pkg_dir = ", pkg_dir))
      # print(paste("data_dir = ", data_dir))
      # print(paste("stan_dir = ", stan_dir))
      
      return(list(pkg_dir = pkg_dir,
                  data_dir = data_dir,
                  stan_dir = stan_dir))
  
}












#' Create a BridgeStan model whilst preserving one TBB runtime
#' @keywords internal
R_fn_create_BridgeStan_model <-  function( lib,
                                          data,
                                          seed,
                                          stanc_args,
                                          make_args,
                                          auto_chunking
) {

        package_name <-  get0( x = ".nicostan_provider_package",
                               envir = environment(),
                               mode = "character",
                               inherits = TRUE,
                               ifnotfound = "NicoStan")
        ##
        R_fn_stop_if_several_TBB_copies_loaded(package_name = package_name)
        if (!(isTRUE(auto_chunking) || isFALSE(auto_chunking))) stop("auto_chunking must be TRUE or FALSE.")
        make_args_chr <-  as.character(unlist(make_args, use.names = FALSE))
        make_args <-  as.list(c("STAN_THREADS=true", make_args_chr[!grepl("^STAN_THREADS=", make_args_chr)]))
        ##
        ## ---- auto-chunking: the library built from stanc's own C++ of the model's Stan file, with auto-chunking on -----------------
        ##
        if (tools::file_ext(lib) == "stan" && auto_chunking) {

                bridgestan_path <-  R_fn_resolve_auto_chunking_bridgestan_path()
                lib <-  R_fn_build_auto_chunking_library(
                      model_file = lib,
                      stanc_args = stanc_args,
                      make_args = make_args,
                      bridgestan_path = bridgestan_path)

        }
        ##
        ## ---- A library is loaded only with the auto_chunking it was built with -----------------------------------------------------
        ##
        if (tools::file_ext(lib) == "so" &&
            !identical(grepl("_auto_chunking_on(_engine_[0-9a-f]+)?_model[.]so$", lib), auto_chunking)) {

                stop("auto_chunking = ", auto_chunking, ", but the library is built with auto-chunking ",
                     if (auto_chunking) "off" else "on", ": ", lib)

        }
        if (tools::file_ext(lib) == "so" && auto_chunking) {

                R_fn_verify_auto_chunking_library_abi(
                      model_so_file = lib,
                      expected_abi_version = 2L)

        }
        ##
        bs_model <-  tryCatch(
              bridgestan::StanModel$new( lib = lib,
                                         data = data,
                                         seed = seed,
                                         stanc_args = stanc_args,
                                         make_args = make_args),
              error = function(condition) {

                    R_fn_stop_if_several_TBB_copies_loaded(package_name = package_name)
                    stop(condition)

              })
        ##
        R_fn_stop_if_several_TBB_copies_loaded(package_name = package_name)
        ##
        return(bs_model)

}




#' init_bs_model_external
#' @export
init_bs_model_external <- function( stream,
                                    compile,
                                    force_recompile,
                                    Stan_data_list,
                                    Stan_model_file_path,
                                    stanc_args,
                                    make_args,
                                    auto_chunking
) {
        tryCatch({
            run_at_exit_1 <- FALSE
      
            if (!(isTRUE(auto_chunking) || isFALSE(auto_chunking))) stop("auto_chunking must be TRUE or FALSE.")
            outs <- get_BayesMVP_Stan_paths()
            pkg_dir <- outs$pkg_dir
            data_dir <- outs$data_dir
            stan_dir <- outs$stan_dir
            ##
            if (length(Stan_data_list) == 0) {
              
                  ##
                  ## ---- a model with NO data: cmdstanr::write_stan_json() would write an ------------------------------------------------
                  ##
                  ## empty ARRAY ([]), but BridgeStan requires an empty OBJECT ({}):
                  json_file_path <- file.path( data_dir,
                                               paste0( "data_empty_",
                                                       if (is.null(stream)) 0 else stream,
                                                       ".json"))
                  ##
                  ## (written atomically - temporary file + rename - since the shared stan_data folder is read by
                  ##  concurrent fits; see fn_write_file_atomically):
                  fn_write_stan_json_atomically( stan_data_list = list(),
                                                 json_file_path = json_file_path)
                  ##
                  validated_json_string <- "{}"
                  
            } else {
              
                  json_file_path <- convert_stan_data_list_to_JSON( stan_data_list = Stan_data_list,
                                                                    pkg_data_dir = data_dir)
                  if (!(is.null(stream))) {
                    json_file_path <- copy_json_with_worker_id( original_path  = json_file_path, 
                                                                ii = stream)
                  } 
                  
                  # Read the raw content
                  raw_content <- paste(readLines(json_file_path), collapse = "")
                  
                  ##
                  ## ---- Proper JSON object (the normal case): no parse / rewrite round trip. --------------------------------------------
                  ##
                  ##      convert_stan_data_list_to_JSON() writes the data with cmdstanr::write_stan_json(), i.e. a
                  ##      JSON object starting with "{", which BridgeStan and CmdStan read natively. The fromJSON /
                  ##      unwrap / write_json / re-read path below is only needed for LEGACY double-encoded files (a
                  ##      JSON string wrapped in an array). For an N = 2500 data set that round trip took ~3.2 s per
                  ##      call, and one fit can reach this function more than once (initialise_model() runs when the
                  ##      model object is created with data, again in R_fn_sample_model, and once more there after a
                  ##      non-identity test re-ordering). A JSON object is therefore only checked with
                  ##      jsonlite::validate() (a C-level syntax check that builds no R object) and passed on
                  ##      unchanged; the file on disk is not rewritten:
                  ##
                  ## (only LEADING white space is trimmed for the "{" check: a two-sided trimws() scans the whole
                  ##  multi-MB string, ~0.5 s for an N = 50000 data set):
                  raw_content_is_JSON_object <-  substr(sub("^\\s+", "", raw_content), 1, 1) == "{"
                  ##
                  if (raw_content_is_JSON_object) {

                        raw_content_JSON_check <-  jsonlite::validate(raw_content)
                        ##
                        if (!isTRUE(raw_content_JSON_check)) {
                              stop(paste0("init_bs_model_external: invalid JSON in file ", json_file_path, ": ",
                                          attr(x = raw_content_JSON_check, which = "err")))
                        }
                        ##
                        validated_json_string <-  raw_content

                  } else {

                  ##
                  ## ---- LEGACY path (JSON not starting with "{", e.g. a double-encoded file): parse, unwrap if --------------------------
                  ##
                  ##      double-encoded, rewrite the file atomically and re-read it:
                  # Try to parse it
                  parsed <- tryCatch({
                    jsonlite::fromJSON(raw_content, simplifyVector = FALSE)
                  }, error = function(e) {

                    stop("Invalid JSON in file: ", e$message)
                  })

                  ##
                  ## ---- the inner JSON of a double-encoded file (a JSON string, or an array of one JSON string), as -----------------
                  ##
                  ##      cmdstanr::write_stan_json() wrote it: written back as it is, never re-encoded by jsonlite, whose
                  ##      auto_unbox turns every array of length 1 into a number (e.g. an array of vector[1] into an array
                  ##      of reals, which BridgeStan refuses); anything else is not Stan data:
                  inner_JSON <-  if (is.character(parsed) && length(parsed) == 1) {
                        parsed
                  } else if (is.list(parsed) && length(parsed) == 1 && is.character(parsed[[1]]) &&
                             length(parsed[[1]]) == 1) {
                        parsed[[1]]
                  } else {
                        NULL
                  }
                  if (is.null(inner_JSON) || substr(sub("^\\s+", "", inner_JSON), 1, 1) != "{" ||
                      !isTRUE(jsonlite::validate(inner_JSON))) {
                        stop(paste0("init_bs_model_external: ", json_file_path, " is neither a JSON object nor a ",
                                    "double-encoded one; write the Stan data with cmdstanr::write_stan_json() ",
                                    "(never jsonlite, whose auto_unbox changes the dimensions of arrays of length 1)."))
                  }
                  ##
                  # Rewritten ATOMICALLY (temporary file + rename): this file is shared by concurrent fits with the
                  # same data, and an in-place rewrite let another process read it half-written ("premature EOF"):
                  fn_write_file_atomically( target_file_path                = json_file_path,
                                            fn_write_to_temporary_file_path = function(temporary_file_path) {

                                                  writeLines( text     = inner_JSON,
                                                              con      = temporary_file_path,
                                                              useBytes = TRUE)
                                            })


                  # Read the validated string for bridgestan
                  validated_json_string <- paste(readLines(json_file_path), collapse = "")

                  } ## end of "else" (LEGACY path) of the "if (raw_content_is_JSON_object)"
                  
            }
            ##
            # if (!(is.null(stream))) {
            #   Stan_model_file_path <- copy_.stan_with_worker_id(original_path  = Stan_model_file_path, 
            #                                                     ii = stream)
            # } 
            ##
            ## stanc_args  -> arguments for the STAN compiler (e.g. list("--O1", "--include-paths=..."))
            ## make_args   -> C++/make options for compiling the generated C++ (e.g.
            ##                list("STAN_THREADS=true") for reduce_sum models). These are
            ##                distinct: stanc_args never affect the C++ compilation flags.
            ##
            ## ---- STAN_THREADS: get_BayesMVP_Stan_paths() exports STAN_THREADS=true to make, so -----------------------------------------
            ##
            ## the model is built with a thread-local autodiff stack (safe for parallel chains).
            ## A model built WITHOUT it has ONE global autodiff stack: concurrent
            ## log_density_gradient calls from parallel chains race on
            ## start_nested()/recover_memory_nested() and abort the session
            ## ("empty_nested() must be false..."). make skips .so files it considers
            ## up-to-date, so a stale non-threads .so would never be rebuilt -- detect
            ## it by its embedded flag and delete it to force a fresh, threads build:
            page_release_linux <-  identical(x = Sys.info()[["sysname"]], y = "Linux")
            model_so_file <-  normalizePath(R_fn_library_of_Stan_model_file(model_file = Stan_model_file_path,
                                                                            auto_chunking = auto_chunking),
                                            mustWork = FALSE)
            model_library_needs_build <-  !file.exists(model_so_file)
            ## (a library older than its Stan file was not built from that file: it was reused before, whatever its
            ##  Stan file, e.g. a nico_reduce_sum version written after its library was built; now the fit stops,
            ##  naming both files and their times, so that the library is built once beforehand, never inside a fit:
            ##  models already built are never built again)
            if (!model_library_needs_build && file.exists(Stan_model_file_path) &&
                (file.info(model_so_file)$mtime < file.info(Stan_model_file_path)$mtime)) {
                  stop(paste0("The model library ", model_so_file, " (", format(file.info(model_so_file)$mtime),
                              ") is older than its Stan file ", Stan_model_file_path, " (",
                              format(file.info(Stan_model_file_path)$mtime), "), so it was not built from it. Build ",
                              "the library again, once, beforehand, in its own process."))
            }
            if (!is.logical(compile) || length(compile) != 1 || is.na(compile) ||
                !is.logical(force_recompile) || length(force_recompile) != 1 || is.na(force_recompile)) {
                  stop("compile and force_recompile must each be TRUE or FALSE.")
            }
            if (model_library_needs_build && !compile) {
                  stop(paste0("compile = FALSE: the model library is missing: ", model_so_file,
                              ". Build it separately before the fit."))
            }
            if (!model_library_needs_build && force_recompile) {
                  stop(paste0("force_recompile = TRUE: the existing library is retained: ", model_so_file,
                              ". Rebuilding an existing library requires a separate build."))
            }
            if (model_library_needs_build) {
                  make_args_chr <-  as.character(unlist(make_args, use.names = FALSE))
                  make_args <-  as.list(c("STAN_THREADS=true", make_args_chr[!grepl("^STAN_THREADS=", make_args_chr)]))
            }
            if (page_release_linux && model_library_needs_build) {
                  memory_compile_options <-  R_fn_bridge_memory_compile_options(
                        model_file = Stan_model_file_path,
                        make_args = make_args,
                        stanc_args = stanc_args,
                        release_header = NULL)
                  original_bridgestan_path <-  R_fn_bundled_bridgestan_path()
                  proof_source <-  tempfile(pattern = "nicostan_parallel_source_", fileext = ".stan")
                  writeLines(R_fn_Stan_parallel_call_names(code = R_fn_read_Stan_source_with_includes(
                        model_file = Stan_model_file_path, stanc_args = memory_compile_options$stanc_args)),
                        con = proof_source, useBytes = TRUE)
                  unit_upstream_proof <-  R_fn_bridge_memory_proof_of_unit_upstream(
                        model_file = proof_source, make_args = memory_compile_options$make_args)
                  page_release_runtime <-  R_fn_bridge_memory_prepare_runtime(
                        unit_upstream_proof = unit_upstream_proof,
                        make_args = memory_compile_options$make_args,
                        release_header = NULL,
                        original_bridgestan_path = original_bridgestan_path,
                        original_runtime_path = NULL,
                        allocator_methods = NULL,
                        runtime_cache_dir = tools::R_user_dir("NicoStan", "cache"))
                  bridgestan::set_bridgestan_path(page_release_runtime$bridgestan_path)
                  run_at_exit_1 <- TRUE
                  ## (the selected runtime may be a reused copy with its own make/local; inspect that actual copy)
                  if (isTRUE(unit_upstream_proof$proven)) {
                        selected_controls <-  R_fn_bridge_memory_build_controls_allow_unit_proof(
                              make_args = memory_compile_options$make_args)
                        if (!isTRUE(selected_controls)) {
                              unit_upstream_proof$proven <-  FALSE
                              unit_upstream_proof$reason <-  attr(selected_controls, "reason")
                              page_release_runtime <-  R_fn_bridge_memory_prepare_runtime(
                                    unit_upstream_proof = unit_upstream_proof,
                                    make_args = memory_compile_options$make_args,
                                    release_header = NULL,
                                    original_bridgestan_path = original_bridgestan_path,
                                    original_runtime_path = NULL,
                                    allocator_methods = NULL,
                                    runtime_cache_dir = tools::R_user_dir("NicoStan", "cache"))
                              bridgestan::set_bridgestan_path(page_release_runtime$bridgestan_path)
                        }
                  }
                  stanc_args <-  memory_compile_options$stanc_args
                  make_args <-  memory_compile_options$make_args
                  page_release_fingerprint_file <-  paste0(
                        tools::file_path_sans_ext(Stan_model_file_path),
                        "_page_release_runtime.txt")
                  page_release_fingerprint <-  paste0(
                        "runtime_key=", page_release_runtime$runtime_key,
                        "; release_header_md5=", memory_compile_options$release_header_md5,
                        "; reduce_sum_upstream_proof=",
                        unit_upstream_proof$reason)
            }
            ## (auto-chunking on: its headers first on the include path, and its flags; the nuisance values read from
            ##  NicoStan's array when the selected runtime holds the nuisance blocks)
            if (auto_chunking && model_library_needs_build) {
                  make_args <-  as.list(R_fn_auto_chunking_make_args(
                        bridgestan_path = R_fn_resolve_auto_chunking_bridgestan_path(),
                        make_args = make_args,
                        nuisance_input = isTRUE(getOption("NicoStan.reduce_sum_nuisance_block", FALSE))))
            }
            model_so_file <-  normalizePath(R_fn_library_of_Stan_model_file(model_file = Stan_model_file_path,
                                                                            auto_chunking = auto_chunking),
                                            mustWork = FALSE)
            ##
            if (file.exists(model_so_file)) {
                  raw_so <-  readBin( con = model_so_file,
                                     what = "raw",
                                     n = file.info(model_so_file)$size)
                  ##
                  if (length(grepRaw( pattern = "STAN_THREADS=false",
                                      x = raw_so,
                                      fixed = TRUE)) > 0) {
                        # unlink(x = c(model_so_file,
                        #              paste0(tools::file_path_sans_ext(Stan_model_file_path), ".o")))
                        stop(paste0("The existing library was built with STAN_THREADS=false and is retained: ",
                                    model_so_file, ". A thread-safe library must be built separately."))
                  }
            }
            ## (an existing library is retained; a runtime fingerprint never triggers a rebuild)
            if (FALSE && page_release_linux && file.exists(model_so_file) &&
                (!R_fn_bridge_memory_has_export(model_so_file) ||
                 !file.exists(page_release_fingerprint_file) ||
                 !identical(x = readLines(con = page_release_fingerprint_file, warn = FALSE),
                            y = page_release_fingerprint))) {
                  # unlink(x = c(model_so_file,
                  #              paste0(tools::file_path_sans_ext(Stan_model_file_path), ".o")))
            }
            ##
            bs_model <- R_fn_create_BridgeStan_model( lib = if (model_library_needs_build) Stan_model_file_path else
                                                            model_so_file,
                                                      data = validated_json_string,
                                                      seed = 123,
                                                      stanc_args = stanc_args,
                                                      make_args = make_args,
                                                      auto_chunking = auto_chunking)
            ## the fingerprint is written only when it differs, and through a temporary file renamed over
            ## it: several processes start fits of the same model at once, and rewriting it in place (writeLines()
            ## empties the file first) let another process read it empty, take the model as stale, delete its .so and
            ## rebuild it whilst other fits were loading it
            # if (page_release_linux) {
            #       writeLines(text = page_release_fingerprint,
            #                  con = page_release_fingerprint_file)
            # }
            if (page_release_linux && model_library_needs_build &&
                !(file.exists(page_release_fingerprint_file) &&
                  identical(x = readLines(con = page_release_fingerprint_file, warn = FALSE),
                            y = page_release_fingerprint))) {
                  temporary_fingerprint_file <-  tempfile(pattern = "page_release_fingerprint_",
                                                         tmpdir = dirname(page_release_fingerprint_file),
                                                         fileext = ".txt.tmp")
                  writeLines(text = page_release_fingerprint,
                             con = temporary_fingerprint_file)
                  if (!all(file.rename(from = temporary_fingerprint_file, to = page_release_fingerprint_file))) stop("file.rename(from = temporary_fingerprint_file, to = page_release_fingerprint_file) is not TRUE")
            }
            
            json_file_path <- normalizePath(json_file_path)
            ##
            Stan_model_file_path <- normalizePath(Stan_model_file_path)
            model_so_file <-  normalizePath(R_fn_library_of_Stan_model_file(model_file = Stan_model_file_path,
                                                                            auto_chunking = auto_chunking),
                                            mustWork = FALSE)
            
            return(list(bs_model = bs_model, 
                        json_file_path = json_file_path, 
                        model_so_file = model_so_file,
                        Stan_model_file_path = Stan_model_file_path,
                        auto_chunking = auto_chunking))
      
        }, finally = if (run_at_exit_1) bridgestan::set_bridgestan_path(original_bridgestan_path))
}





















