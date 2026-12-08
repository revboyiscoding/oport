cmake_minimum_required(VERSION 3.20)
project(orbisport C CXX)

# Layout:
#   src/      OrbisPort loader, runtime, HLE libraries, per-game patches, and GPU layer
#   config/   Per-game default INI profiles and CPU write-signal hook definitions
#   external/ Third-party dependencies
#   cmake/    Build helper scripts
#
# Windows build (MSYS2 CLANG64 toolchain: clang, clang++, ninja):
#   cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo
#   cmake --build build
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

file(GLOB_RECURSE ORBIS_SOURCES CONFIGURE_DEPENDS
    src/loader/*.c src/runtime/*.c src/common/*.c src/hle/*.c src/games/*.c)
add_executable(orbisport ${ORBIS_SOURCES})
target_include_directories(orbisport PRIVATE src src/gpu/shim/gow3 external/LibAtrac9/C/src)
target_compile_options(orbisport PRIVATE -Wall -Wextra -Wno-unused-parameter -fno-strict-aliasing)
target_compile_definitions(orbisport PRIVATE _WIN32_WINNT=0x0A00)
# The render tracer's hooks read the game's frame chain through their own frame pointer.
set_source_files_properties(src/games/tlou/tlou_render_trace.c PROPERTIES COMPILE_OPTIONS -fno-omit-frame-pointer)

if(WIN32)
    # Keep process heaps/stacks low and out of the way of guest virtual memory mappings.
    target_link_options(orbisport PRIVATE -Wl,--disable-high-entropy-va -mconsole -Wl,--pdb=)
    target_link_libraries(orbisport PRIVATE winmm ws2_32 pthread onecore z deflate crypto dbghelp)
endif()

# GPU: shadPS4 video core with OrbisPort's Vulkan/memory shim (src/gpu/). Set ORBIS_GPU=OFF
# to build the CPU-side runtime alone.
option(ORBIS_GPU "Build and link the GPU library" ON)
if(ORBIS_GPU)
    add_subdirectory(src/gpu)
    target_link_libraries(orbisport PRIVATE orbisgpu)
endif()

# LibAtrac9 (MIT, Alex Barney): ATRAC9 audio decoding behind libSceAjm.
file(GLOB ATRAC9_SOURCES CONFIGURE_DEPENDS external/LibAtrac9/C/src/*.c)
add_library(atrac9 STATIC ${ATRAC9_SOURCES})
target_compile_options(atrac9 PRIVATE -w)
target_link_libraries(orbisport PRIVATE atrac9)

if(WIN32)
    # Deploy config/ and non-system runtime DLLs next to orbisport.exe so users can launch
    # games directly from cmd or by dropping a .pkg / game folder onto the executable.
    get_filename_component(ORBIS_TOOLCHAIN_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
    add_custom_command(TARGET orbisport POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/config" "$<TARGET_FILE_DIR:orbisport>/config"
        COMMAND ${CMAKE_COMMAND}
            "-DEXE=$<TARGET_FILE:orbisport>"
            "-DOUT_DIR=$<TARGET_FILE_DIR:orbisport>"
            "-DBIN_DIR=${ORBIS_TOOLCHAIN_BIN}"
            -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDeps.cmake"
        COMMENT "Deploying config/ and runtime DLLs next to orbisport.exe")
endif()
