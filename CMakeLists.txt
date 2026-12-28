# SPDX-License-Identifier: Apache-2.0
# radiance-gguf-pack -- serve a llama.cpp GGUF exactly (its blocks as stored) on UNMODIFIED stock
# Radiance 2.14.0 (plugin ABI 54), as out-of-tree plugins, the way keptn42/radiance-ktq ships KTQ.
#
# Built against an installed radiance prefix only, never against Radiance's sources (the copies
# under vendor/ are listed in radiance-target.json with the upstream file and commit each came from):
#
#   cmake -S pack -B build -G Ninja -DCMAKE_PREFIX_PATH=<radiance prefix>   # e.g. /opt/radiance
#   cmake --build build
#   ctest --test-dir build -L host
#
# The stock image's /opt/radiance is such a prefix (abi/ and arch/common/ headers, lib/cmake/radiance,
# the HIP build facts); tools/build.sh extracts it and builds in a ROCm builder image. The result,
# build/radiance_home/, is a plugin directory to put ahead of the image's:
#
#   docker run -v $PWD/build/radiance_home:/plugins:ro \
#       -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance stilldeadcode/radiance:2.14.0 ...
#
# Plugins:
#   architectures/gguf_exact.so  llama and qwen3 GGUFs served from their blocks (arch/gguf_exact)
#   architectures/gguf_exact_qwen4.so  qwen4exp GGUFs (Qwen4-35B-A3B) served from their blocks
#   kernels/ggx_r4d.so           the GGUF block ops on RDNA4 (gfx1201), the series' libr4d rows
#   kernels/ggx_host.so          the GGUF block ops on the host for the block types stock cannot rebuild
#   quantizers/ggx_import.so     `ggx`, the importer: a GGUF tensor's own blocks written as their planes
#                                by stock rad-convert, for the block types it imports only through a rule
cmake_minimum_required(VERSION 3.21)
project(radiance_gguf_pack LANGUAGES C CXX)
# The release name: the Radiance release the pack is built for, then the pack's own version
# (radiance-ktq's scheme). It is each plugin's version string and the tarball's name.
set(GGUF_PACK_VERSION "2.14.0-r0.1.0")

find_package(radiance 54 REQUIRED)
if(NOT RADIANCE_ABI_VERSION EQUAL 54)
  message(FATAL_ERROR "this pack is written against Radiance 2.14.0 (plugin ABI 54); the radiance "
                      "found at ${RADIANCE_INCLUDE_DIR} is ABI ${RADIANCE_ABI_VERSION}")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
rad_plugin_defaults()

option(GGUF_PACK_BUILD_HIP   "Build the device kernel library ggx_r4d (needs ROCm with gfx1201)" ON)
option(GGUF_PACK_BUILD_TESTS "Build the host tests" ON)
if(GGUF_PACK_BUILD_TESTS)
  enable_testing()
endif()

set(PACK_SRC ${CMAKE_CURRENT_SOURCE_DIR})

# libquant's GGUF block definitions (plane kinds, unpack and pack, dequantisation) as the series'
# K1 has them (48b1f031: pack and dequant for every llama.cpp block type), compiled into each plugin
# that names a weight's GGUF type, as the tree's rad_add_arch_ggml_plugin compiles them into
# deepseek41 and nemotronh. Nothing is linked: the ABI headers stay the whole contract with the
# engine. The plane layout of the types stock imports is unchanged by K1, so a container stock
# rad-convert wrote reads the same through either copy.
set(PACK_LQ ${PACK_SRC}/vendor/libquant)
set(PACK_LQ_SOURCES ${PACK_LQ}/lq_ggml_planes.cpp ${PACK_LQ}/lq_ggml_tables.cpp)

# -Bsymbolic on every plugin: the stock executables export libquant's lq::ggml::{plane_kind,
# pack_of, dequant_of, encoding_of, write_shared, f16_to_f32} (nm -D on radiance and rad-convert),
# and an executable's exported definition interposes on a dlopened library's own. Without it a
# plugin's calls reach stock's pack_of, which has 9 of the pack's 21 types (seen on 2.10.1, whose had no
# q4_K: bonsai17-Q4_K refused as "no kernel reads" with K1 compiled in). Every vendored copy binds to
# itself.
function(pack_bind_local tgt)
  target_link_options(${tgt} PRIVATE -Wl,-Bsymbolic)
endfunction()

# The release name reaches each plugin through the one file that states its plugin info, so a new
# name rebuilds five small units and not the device kernels.
set_source_files_properties(
  ${PACK_SRC}/arch/gguf_exact/gguf_exact.cpp
  ${PACK_SRC}/arch/gguf_exact_qwen4/gguf_exact_qwen4.cpp
  ${PACK_SRC}/kernels/ggx_host/ggx_rows.cpp
  ${PACK_SRC}/kernels/ggx_r4d/ggx_r4d_rows.cpp
  ${PACK_SRC}/quant/ggx_import/ggx_import.cpp
  PROPERTIES COMPILE_DEFINITIONS "GGUF_PACK_VERSION=\"${GGUF_PACK_VERSION}\"")

# ---------------------------------------------------------------- gguf_exact (architecture)
# Built against the vendored arch/common headers (vendor/radiance/arch: stock 2.14.0's, with the
# series' part-by-part GGUF linears, Llama 3 rotary scaling and the add_rmsnorm fold; see
# radiance-target.json), which come ahead of the installed ones on the include path.
rad_add_plugin(gguf_exact architectures
  SOURCES ${PACK_SRC}/arch/gguf_exact/gguf_exact.cpp ${PACK_LQ_SOURCES}
  INCLUDES ${PACK_SRC}/vendor/radiance ${PACK_LQ} ${RADIANCE_INCLUDE_DIR}/arch)
# The installed arch/ directory comes last on the quoted-include path: the vendored headers include
# their siblings by bare name (rad_arch.h, rad_calib_rows.h, ...), and the ones the pack does not
# carry are the installed ones. Vendored copies stay ahead of the installed ones of the same name.
target_compile_definitions(gguf_exact PRIVATE RAD_ARCH_HAVE_GGML=1)
pack_bind_local(gguf_exact)
# The engine dlopens plugins RTLD_NOW | RTLD_LOCAL and the rad_* builder functions come from the
# executable, so they stay undefined here; tools/check-symbols.sh checks each one against what the
# stock binaries export (an ABI function stock lacks would fail the load, not this link).

# ---------------------------------------------------------------- gguf_exact_qwen4 (architecture)
# Stock's qwen4exp_fp8 plugin with the series' GGUF serving (arch/gguf_exact_qwen4), over the same
# vendored rad_linear.h and the blocks the series changes (gdn_q, hc, moe_q, dflash2).
rad_add_plugin(gguf_exact_qwen4 architectures
  SOURCES ${PACK_SRC}/arch/gguf_exact_qwen4/gguf_exact_qwen4.cpp ${PACK_LQ_SOURCES}
  INCLUDES ${PACK_SRC}/vendor/radiance ${PACK_LQ} ${RADIANCE_INCLUDE_DIR}/arch)
target_compile_definitions(gguf_exact_qwen4 PRIVATE RAD_ARCH_HAVE_GGML=1)
pack_bind_local(gguf_exact_qwen4)

# ---------------------------------------------------------------- ggx_host (host kernels)
# stock libref's GGUF block kernels (vendor/libref/ref_ggml.cpp, unchanged) over K1's libquant, as
# rows for the types stock does not rebuild. libref's flags: -ffp-contract=off (each a*b + c rounds
# twice, as the reference does) and OpenMP over output rows when the toolchain has it.
set(PACK_REF ${PACK_SRC}/vendor/libref)
rad_add_plugin(ggx_host kernels
  SOURCES ${PACK_SRC}/kernels/ggx_host/ggx_rows.cpp ${PACK_REF}/ref_ggml.cpp
          ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp
  INCLUDES ${PACK_LQ} ${PACK_REF} ${PACK_SRC}/kernels/common)
target_compile_definitions(ggx_host PRIVATE REF_HAVE_GGML=1)
target_compile_options(ggx_host PRIVATE -ffp-contract=off)
pack_bind_local(ggx_host)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ggx_host PRIVATE OpenMP::OpenMP_CXX)
else()
  message(WARNING "ggx_host: no OpenMP -- its rows run single-threaded")
endif()

# ---------------------------------------------------------------- ggx_import (quantiser)
# `ggx`: for a weight a recipe rule gives it, the GGUF tensors' own blocks unpacked into libquant's
# planes (K1's plane table, the same copy the other plugins read them through). It quantises
# nothing; the f32 stock rad-convert hands over is compared with K1's dequantisation of the blocks
# it writes, so it is compiled as stock libquant is (-ffp-contract=off -fno-fast-math): the two
# dequantisers then round alike. No engine symbol beyond the C++ runtime: it reads the GGUF itself.
rad_add_plugin(ggx_import quantizers
  SOURCES ${PACK_SRC}/quant/ggx_import/ggx_import.cpp
          ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp
  INCLUDES ${PACK_SRC}/quant/ggx_import ${PACK_LQ})
target_compile_options(ggx_import PRIVATE -ffp-contract=off -fno-fast-math)
pack_bind_local(ggx_import)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ggx_import PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------- ggx_r4d (RDNA4 kernels)
# The series' libr4d GGUF block family (vendor/libr4d: r4d_ds41_ggml.hip and the WMMA, multi-row and
# one-row units; stock libr4d's internal headers), with a row table and exports of its own
# (kernels/ggx_r4d). Compiled for gfx1201 only, with the SDK's device flags (rad_hipify:
# -ffp-contract=off, -O3, uncompressed offload bundles); HIP_STANDARD 17 as libr4d.
set(PACK_R4D ${PACK_SRC}/vendor/libr4d)
# r4d_ggml_k1: the one-row Q4_K / Q6_K decode GEMV (31e55371), tried by r4d_ds41_ggml_mr's entry for
# the calls its multi-row table does not take.
# r4d_ggml_q4kw: Q4_K at M <= 48 on the bf16 WMMA, tried first from a crossover M of the shape on.
set(PACK_R4D_UNITS r4d_ds41_ggml r4d_ggml_wmma r4d_ds41_ggml_mr r4d_ggml_k1 r4d_ggml_q4kw)
set(GGUF_PACK_HIP OFF)
if(GGUF_PACK_BUILD_HIP)
  if(RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    rad_plugin_gpu_targets(PACK_GPU_TARGETS "^gfx1201$")
    if(PACK_GPU_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES "${PACK_GPU_TARGETS}")
      enable_language(HIP)
      rad_hip_rule_fixes()
      set(GGUF_PACK_HIP ON)
    else()
      message(WARNING "ggx_r4d: gfx1201 is not among RAD_GPU_TARGETS (${RAD_GPU_TARGETS}); "
                      "building without the device library")
    endif()
  else()
    message(WARNING "ggx_r4d: the radiance SDK found has no HIP build; building without the "
                    "device library")
  endif()
endif()
if(GGUF_PACK_HIP)
  set(PACK_R4D_HIP "")
  foreach(u ${PACK_R4D_UNITS})
    list(APPEND PACK_R4D_HIP ${PACK_R4D}/${u}.hip)
  endforeach()
  list(APPEND PACK_R4D_HIP ${PACK_SRC}/kernels/ggx_r4d/ggx_ops.hip)
  rad_add_plugin(ggx_r4d kernels
    SOURCES     ${PACK_SRC}/kernels/ggx_r4d/ggx_r4d_rows.cpp
                ${PACK_SRC}/kernels/ggx_r4d/ggx_r4d_shapes.cpp
                ${PACK_R4D}/r4d_ds41_ggml_layout.cpp
                ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp
    HIP_SOURCES ${PACK_R4D_HIP}
    GPU_TARGETS ${PACK_GPU_TARGETS}
    INCLUDES    ${PACK_R4D} ${PACK_LQ} ${PACK_SRC}/kernels/common)
  target_compile_definitions(ggx_r4d PRIVATE R4D_HAVE_GGML=1)
  set_target_properties(ggx_r4d PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  pack_bind_local(ggx_r4d)
endif()

# ---------------------------------------------------------------- tests (host)
if(GGUF_PACK_BUILD_TESTS)
  add_subdirectory(tests)
endif()
