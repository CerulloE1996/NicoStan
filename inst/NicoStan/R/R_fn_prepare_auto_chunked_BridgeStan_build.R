##
## ---- The R code of NicoStan this R session runs is the R code installed now: a session that loaded NicoStan before it
##      was installed again still runs the old R code, so every build and fit of such a session stops here
##
R_fn_stop_if_this_R_session_runs_older_NicoStan_code_than_the_one_installed <-  function() {

        md5_of_the_R_code_loaded <-  getOption("NicoStan_md5_of_the_R_code_loaded")
        if (is.null(md5_of_the_R_code_loaded) || is.na(md5_of_the_R_code_loaded)) return(NULL)
        R_code_installed_now <-  file.path(system.file(package = "NicoStan"), "R", "NicoStan.rdb")
        md5_of_the_R_code_installed_now <-  unname(tools::md5sum(R_code_installed_now))
        if (!identical(md5_of_the_R_code_loaded, md5_of_the_R_code_installed_now)) {
                stop(paste0("This R session runs the NicoStan R code it loaded before NicoStan was installed again (",
                            R_code_installed_now, " changed since). Restart R, so that what is run is what is ",
                            "installed."))
        }
        return(NULL)

}
##
## ---- Per-session cache of the engine's fingerprint in the package namespace environment: hashed on the first call
##      of the R session and reused for every later call, so an engine landing mid-run never moves the expected .so
##      filename between passes
##
.NicoStan_engine_fingerprint_cache <-  new.env(parent = emptyenv())
##
## ---- The fingerprint of the C++ a library is built from: every file of the installed NicoStan's
##      include_of_auto_chunking, include and bridgestan folders, by its path, size and time changed (about 0.5 s);
##      it is part of the library's file name, so a library built before any change of the engine is never loaded,
##      and the library is built again from the engine installed now; read once per R session and cached above
##
R_fn_fingerprint_of_the_engine_of_the_installed_NicoStan <-  function() {

        if (exists(x        = "fingerprint",
                   envir    = .NicoStan_engine_fingerprint_cache,
                   inherits = FALSE)) {
                return(get(x        = "fingerprint",
                           envir    = .NicoStan_engine_fingerprint_cache,
                           inherits = FALSE))
        }
        installed_NicoStan <-  system.file(package = "NicoStan")
        files_of_the_engine <-  sort(unlist(lapply(X = file.path(installed_NicoStan,
                                                                 c("include_of_auto_chunking", "include",
                                                                   "bridgestan")),
                                                   FUN = list.files,
                                                   recursive = TRUE,
                                                   full.names = TRUE,
                                                   all.files = TRUE)),
                                    method = "radix")
        ## (the objects and dependency files a build writes into the bridgestan folder are its outputs, not the
        ##  engine: left in, every build moved the fingerprint and its own library was then "not built")
        ## (and the lock file the bridge object's recipe opens beside it, $@.lock (bridgestan/Makefile:62), so one writer
        ##  builds each bridge object: made by the first build, it would move the fingerprint between build and launch)
        files_of_the_engine <-  files_of_the_engine[!grepl("[.](o|d)$|[.]o[.]lock$", files_of_the_engine)]
        ## (nor the one-time outputs of the first build after an install: the sundials archives and the tbb build folder
        ##  of Stan Math's lib; left in, the first build moved the fingerprint mid-build and its library was "not built")
        files_of_the_engine <-  files_of_the_engine[!grepl("[.]a$|/stan_math/lib/tbb/", files_of_the_engine)]
        information_of_the_files <-  file.info(files_of_the_engine, extra_cols = FALSE)
        key_of_the_engine <-  paste(files_of_the_engine,
                                    information_of_the_files$size,
                                    as.numeric(information_of_the_files$mtime),
                                    sep = "|",
                                    collapse = "\n")
        file_of_the_key <-  tempfile(pattern = "fingerprint_of_the_engine_", fileext = ".txt")
        writeLines(text = key_of_the_engine, con = file_of_the_key, useBytes = TRUE)
        fingerprint_of_the_engine <-  substr(unname(tools::md5sum(file_of_the_key)), 1, 12)
        unlink(file_of_the_key)
        assign(x     = "fingerprint",
               value = fingerprint_of_the_engine,
               envir = .NicoStan_engine_fingerprint_cache)
        return(fingerprint_of_the_engine)

}
##
## ---- The library of a Stan file, with AUTO-CHUNKING on or off; with it on, built from the engine installed now (the
##      library with it off keeps BridgeStan's own name, <stem>_model.so, which BridgeStan writes itself) ------------------
##
R_fn_library_of_Stan_model_file <-  function(model_file,
                                             auto_chunking) {

        if (!(isTRUE(auto_chunking) || isFALSE(auto_chunking))) stop("auto_chunking must be TRUE or FALSE.")
        R_fn_stop_if_this_R_session_runs_older_NicoStan_code_than_the_one_installed()
        stem <-  tools::file_path_sans_ext(normalizePath(model_file, mustWork = FALSE))
        if (!auto_chunking) return(paste0(stem, "_model.so"))
        fingerprint_of_the_engine <-  R_fn_fingerprint_of_the_engine_of_the_installed_NicoStan()
        return(paste0(stem, "_auto_chunking_on_engine_", fingerprint_of_the_engine, "_model.so"))

}
