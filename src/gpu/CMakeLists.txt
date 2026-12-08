# OrbisPort GPU library: shadPS4 video core + shader recompiler + Gnm/VideoOut drivers and
# shadPS4 event queues, with SpartanPort's shim and shader-cache work (see VENDOR.txt).
cmake_minimum_required(VERSION 3.24)
project(orbisgpu LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
# Frame pointers keep the loader's thread dumps (watchdog, SIGUSR2 sampling) walkable.
add_compile_options(-fno-omit-frame-pointer)

# spartanport: link-time optimization (ORBIS_LTO, default on) and profile-guided optimization
# (ORBIS_PGO: off, generate = instrumented build writing into ORBIS_PGO_DIR, use = build with that
# profile). Covers orbisgpu and the static libraries linked into it. No -march: the same build
# runs on the Steam Deck.
option(ORBIS_LTO "Link-time optimization of orbisgpu" ON)
set(ORBIS_PGO "off" CACHE STRING "Profile-guided optimization: off, generate, use")
set(ORBIS_PGO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../pgo" CACHE PATH "Profile directory")
if (ORBIS_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT orbis_ipo_ok OUTPUT orbis_ipo_error)
    if (orbis_ipo_ok)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    else()
        message(WARNING "LTO unavailable: ${orbis_ipo_error}")
    endif()
endif()
if (ORBIS_PGO STREQUAL "generate")
    # Atomic counters: the GPU, recording, preparation and copy threads run the same code.
    add_compile_options(-fprofile-generate=${ORBIS_PGO_DIR} -fprofile-update=atomic)
    add_link_options(-fprofile-generate=${ORBIS_PGO_DIR})
    add_compile_definitions(ORBIS_PGO_GENERATE)
elseif (ORBIS_PGO STREQUAL "use")
    # Partial training keeps unprofiled code optimized normally; counters from concurrent
    # threads can be slightly inconsistent (correction). Functions changed since the profile
    # (or built differently for it, orbisgpu_init) are compiled without it.
    add_compile_options(-fprofile-use=${ORBIS_PGO_DIR} -fprofile-partial-training
                        -fprofile-correction -Wno-missing-profile -Wno-coverage-mismatch)
endif()

set(ORBIS_EXTERNAL ${CMAKE_CURRENT_SOURCE_DIR}/../../external)

find_package(Vulkan REQUIRED)
find_package(fmt REQUIRED)
find_package(Boost REQUIRED)
# spartanport (Windows): MSYS2 has no magic_enum/miniz packages; the submodules are used instead.
find_package(magic_enum QUIET)
if (NOT magic_enum_FOUND)
    add_library(magic_enum INTERFACE)
    add_library(magic_enum::magic_enum ALIAS magic_enum)
    target_include_directories(magic_enum INTERFACE ${ORBIS_EXTERNAL}/magic_enum/include
                                                    ${ORBIS_EXTERNAL}/magic_enum/include/magic_enum)
endif()
find_package(tsl-robin-map REQUIRED)
find_package(VulkanMemoryAllocator CONFIG QUIET)
if (NOT VulkanMemoryAllocator_FOUND)
    # MSYS2 ships the header (include/vma/vk_mem_alloc.h) without a CMake package.
    find_path(VMA_INCLUDE_DIR vk_mem_alloc.h PATH_SUFFIXES vma REQUIRED)
    add_library(VulkanMemoryAllocator INTERFACE)
    add_library(GPUOpen::VulkanMemoryAllocator ALIAS VulkanMemoryAllocator)
    target_include_directories(VulkanMemoryAllocator INTERFACE ${VMA_INCLUDE_DIR})
endif()
find_package(PkgConfig REQUIRED)
pkg_check_modules(XXHASH REQUIRED IMPORTED_TARGET libxxhash)
pkg_check_modules(SDL3 REQUIRED IMPORTED_TARGET sdl3)
if (NOT WIN32)
    pkg_check_modules(X11 REQUIRED IMPORTED_TARGET x11)
endif()
find_package(miniz QUIET)
if (NOT miniz_FOUND)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_FUZZERS OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
    add_subdirectory(${ORBIS_EXTERNAL}/miniz ${CMAKE_CURRENT_BINARY_DIR}/miniz EXCLUDE_FROM_ALL)
    unset(CMAKE_POLICY_VERSION_MINIMUM)
    add_library(miniz::miniz ALIAS miniz)
endif()
find_package(Zydis REQUIRED)
find_program(GLSLANG_COMPILER NAMES glslang glslangValidator REQUIRED)

set(SIRIT_USE_SYSTEM_SPIRV_HEADERS OFF CACHE BOOL "" FORCE)
add_subdirectory(${ORBIS_EXTERNAL}/sirit ${CMAKE_CURRENT_BINARY_DIR}/sirit EXCLUDE_FROM_ALL)

# spartanport: FSR 3.1 temporal upscaling / frame generation, native Vulkan (MIT, FireBurn/FSR-Vulkan).
set(FFX_VK_PORTABLE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FFX_VK_PORTABLE_BUILD_PROBE OFF CACHE BOOL "" FORCE)
add_subdirectory(${ORBIS_EXTERNAL}/fsr-vulkan ${CMAKE_CURRENT_BINARY_DIR}/fsr-vulkan EXCLUDE_FROM_ALL)

# Host shaders -> headers (same scheme as shadPS4's host_shaders/CMakeLists.txt).
set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/shadps4/video_core/host_shaders)
set(SHADER_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/include)
set(SHADER_DIR ${SHADER_INCLUDE}/video_core/host_shaders)
set(SHADER_HEADERS "")
function(add_host_shader FILENAME SHADER_NAME)
    set(OUT ${SHADER_DIR}/${SHADER_NAME}.h)
    string(TOUPPER ${SHADER_NAME} SYMBOL)
    set(DEFINES ${ARGN})
    list(TRANSFORM DEFINES PREPEND "-D")
    add_custom_command(OUTPUT ${OUT}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_DIR}
        COMMAND ${GLSLANG_COMPILER} --target-env vulkan1.3 -o ${OUT} --vn ${SYMBOL} ${DEFINES} ${SHADER_SRC}/${FILENAME}
        COMMAND ${CMAKE_COMMAND} "-DHEADER_FILE=${OUT}" -P ${SHADER_SRC}/AddShaderHeaderInclude.cmake
        DEPENDS ${SHADER_SRC}/${FILENAME} VERBATIM)
    set(SHADER_HEADERS ${SHADER_HEADERS} ${OUT} PARENT_SCOPE)
endfunction()
add_host_shader(color_to_ms_depth.frag color_to_ms_depth_frag)
add_host_shader(color_to_ms_depth.frag color_to_ms_depth_fallback_frag SAMPLE_FALLBACK=1)
add_host_shader(ms_image_blit.frag ms_image_blit_frag)
add_host_shader(ms_image_blit.frag ms_image_blit_msaa_frag SRC_MSAA=1)
add_host_shader(fault_buffer_process.comp fault_buffer_process_comp)
add_host_shader(fs_tri.vert fs_tri_vert)
add_host_shader(fsr.comp fsr_easu_comp SAMPLE_EASU=1)
add_host_shader(fsr.comp fsr_rcas_comp SAMPLE_RCAS=1)
add_host_shader(post_process.frag post_process_frag)
add_host_shader(camera_motion.comp camera_motion_comp)
add_host_shader(upscale_merge.comp upscale_merge_comp)
add_host_shader(upscale_reactive.comp upscale_reactive_comp)
add_host_shader(taa.comp taa_comp)
add_host_shader(taa_sharpen.comp taa_sharpen_comp)
add_host_shader(taa_sharpen.comp taa_sharpen_ldr_comp LDR_OUTPUT=1)
add_host_shader(buffer_multi_copy.comp buffer_multi_copy_comp)
add_host_shader(particle_tail_fill.comp particle_tail_fill_comp)
add_host_shader(gpu_fixup.comp gpu_fixup_comp)
add_host_shader(depth_resample.frag depth_resample_frag)
add_host_shader(depth_resample.frag depth_stencil_resample_frag HAS_STENCIL=1)
add_host_shader(depth_resample.frag depth_stencil_bits_frag STENCIL_BITS=1)
add_host_shader(camera_motion.comp camera_motion_debug_comp DEBUG_OVERLAY=1)
foreach(BPP IN ITEMS 8 16 32 64 96 128)
    add_host_shader(tiling.comp tiling_micro_${BPP}_comp BITS_PER_PIXEL=${BPP} IS_MACRO_TILED=0)
    add_host_shader(tiling.comp tiling_macro_${BPP}_comp BITS_PER_PIXEL=${BPP} IS_MACRO_TILED=1)
endforeach()
add_custom_target(host_shaders DEPENDS ${SHADER_HEADERS})

file(GLOB_RECURSE VIDEO_CORE CONFIGURE_DEPENDS shadps4/video_core/*.cpp)
file(GLOB_RECURSE RECOMPILER CONFIGURE_DEPENDS shadps4/shader_recompiler/*.cpp)
set(COMMON
    shadps4/common/decoder.cpp shadps4/common/error.cpp
    shadps4/common/io_file.cpp shadps4/common/native_clock.cpp shadps4/common/number_utils.cpp
    shadps4/common/path_util.cpp shadps4/common/rdtsc.cpp shadps4/common/spin_lock.cpp shadps4/common/recursive_lock.cpp
    shadps4/common/string_util.cpp shadps4/common/thread.cpp shadps4/common/signal_context.cpp
    shim/common/logging/log.cpp)
file(GLOB AVPLAYER CONFIGURE_DEPENDS shadps4/core/libraries/avplayer/*.cpp)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale libswresample)
file(GLOB SHIM_SOURCES CONFIGURE_DEPENDS shim/*.cpp shim/*/*.cpp)
# Windows: a DLL cannot leave the runtime_* symbols for the loader executable to resolve, so
# the library is built statically and linked directly into the executable.
if (WIN32)
    set(ORBISGPU_KIND STATIC)
else()
    set(ORBISGPU_KIND SHARED)
endif()
add_library(orbisgpu ${ORBISGPU_KIND} ${VIDEO_CORE} ${RECOMPILER} ${COMMON} ${SHIM_SOURCES}
    shadps4/core/libraries/gnmdriver/gnmdriver.cpp
    shadps4/core/libraries/videoout/driver.cpp shadps4/core/libraries/videoout/video_out.cpp
    shadps4/core/libraries/kernel/equeue.cpp ${AVPLAYER}
    shadps4/core/libraries/videodec/video_utils.cpp)
add_dependencies(orbisgpu host_shaders)
# In-game HUD overlay (FPS counter, shader cache loading, save/IME dialogs): Dear ImGui
# (${ORBIS_EXTERNAL}/imgui, MIT) with its Vulkan backend, and an embedded Cyrillic font
# (${ORBIS_EXTERNAL}/fonts).
target_sources(orbisgpu PRIVATE ${ORBIS_EXTERNAL}/imgui/imgui.cpp ${ORBIS_EXTERNAL}/imgui/imgui_draw.cpp
    ${ORBIS_EXTERNAL}/imgui/imgui_tables.cpp ${ORBIS_EXTERNAL}/imgui/imgui_widgets.cpp
    ${ORBIS_EXTERNAL}/imgui/backends/imgui_impl_vulkan.cpp)
target_include_directories(orbisgpu PRIVATE ${ORBIS_EXTERNAL}/imgui ${ORBIS_EXTERNAL}/imgui/backends)
target_compile_definitions(orbisgpu PRIVATE IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    ORBIS_FONT_PATH="${ORBIS_EXTERNAL}/fonts/DejaVuSans.ttf")
set_source_files_properties(shim/orbis_overlay.cpp PROPERTIES
    OBJECT_DEPENDS ${ORBIS_EXTERNAL}/fonts/DejaVuSans.ttf)
target_include_directories(orbisgpu PRIVATE shim shadps4 ${SHADER_INCLUDE} ${ORBIS_EXTERNAL}/gcn/include ${ORBIS_EXTERNAL}/half/include)
target_compile_definitions(orbisgpu PRIVATE BOOST_ASIO_STANDALONE NDEBUG)
target_compile_options(orbisgpu PRIVATE -Wno-deprecated-declarations -Wno-missing-field-initializers)
# Runtime symbols (runtime_memory_*, runtime_process_*) resolve against the loader executable.
if (NOT WIN32)
    target_link_options(orbisgpu PRIVATE -Wl,--allow-shlib-undefined)
endif()
target_link_libraries(orbisgpu PRIVATE ffx-vulkan::portable ffx-vulkan::fsr4-v07-vulkan)
target_link_libraries(orbisgpu PUBLIC Vulkan::Headers fmt::fmt Boost::headers magic_enum::magic_enum
    tsl::robin_map GPUOpen::VulkanMemoryAllocator PkgConfig::XXHASH PkgConfig::SDL3 PkgConfig::FFMPEG miniz::miniz Zydis::Zydis sirit)
target_include_directories(orbisgpu PRIVATE ${ORBIS_EXTERNAL}/xbyak)
if (WIN32)
    # Guest code is entered with the System V ABI; NOMINMAX/WIN32_LEAN_AND_MEAN keep
    # <windows.h> out of the way of std::min/max and the Vulkan/SDL headers.
    target_compile_definitions(orbisgpu PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(orbisgpu PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/shim/orbis_win_compat.h)
    target_link_libraries(orbisgpu PUBLIC Vulkan::Vulkan ws2_32 bcrypt ntdll synchronization winmm pdh)
else()
    target_link_libraries(orbisgpu PUBLIC PkgConfig::X11)
endif()

# OrbisPort: the loader, tests and GoW3 tools of SpartanPort's file are not built here; the
# library links into orbisport.exe (root CMakeLists.txt), which provides the runtime_* symbols.
