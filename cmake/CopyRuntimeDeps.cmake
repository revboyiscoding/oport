# Copies non-system runtime DLLs next to orbisport.exe so it can run directly
# from cmd or drag-and-drop without requiring toolchain directories on PATH.

if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()

if(NOT DEFINED EXE OR NOT DEFINED OUT_DIR)
    message(FATAL_ERROR "CopyRuntimeDeps.cmake requires EXE and OUT_DIR")
endif()

set(_search_dirs "")
if(DEFINED BIN_DIR AND EXISTS "${BIN_DIR}")
    list(APPEND _search_dirs "${BIN_DIR}")
endif()

file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${EXE}"
    DIRECTORIES ${_search_dirs}
    RESOLVED_DEPENDENCIES_VAR _resolved
    UNRESOLVED_DEPENDENCIES_VAR _unresolved
    PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*"
    POST_EXCLUDE_REGEXES ".*[Ss]ystem32.*" ".*[Ss][Yy][Ss][Ww][Oo][Ww]64.*" ".*[Ww]indows.*" ".*[Ww]in[Ss]x[Ss].*"
)

foreach(_dep IN LISTS _resolved)
    get_filename_component(_name "${_dep}" NAME)
    file(COPY_FILE "${_dep}" "${OUT_DIR}/${_name}" ONLY_IF_DIFFERENT)
endforeach()
