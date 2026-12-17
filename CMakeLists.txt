# SPDX-License-Identifier: Apache-2.0
# radiance-gguf-pack -- serve a llama.cpp GGUF exactly (its blocks as stored) on UNMODIFIED stock
# Radiance 2.10.1 (plugin ABI 51), as out-of-tree plugins, the way keptn42/radiance-ktq ships KTQ.
#
# Built against an installed radiance prefix only, never against Radiance's sources (the copies
# under vendor/ are listed in radiance-target.json with the upstream file and commit each came from):
#
#   cmake -S pack -B build -G Ninja -DCMAKE_PREFIX_PATH=<radiance prefix>   # e.g. /opt/radiance
#   cmake --build build
#
# The stock image's /opt/radiance is such a prefix (abi/ and arch/common/ headers, lib/cmake/radiance,
# the HIP build facts). The result,
# build/radiance_home/, is a plugin directory to put ahead of the image's:
#
#   docker run -v $PWD/build/radiance_home:/plugins:ro \
#       -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance stilldeadcode/radiance:2.10.1 ...
#
# Plugins:
#   architectures/gguf_exact.so  llama and qwen3 GGUFs served from their blocks (arch/gguf_exact)
#   kernels/ggx_host.so          the GGUF block ops on the host for the block types stock cannot rebuild
cmake_minimum_required(VERSION 3.21)
project(radiance_gguf_pack VERSION 0.1.0 LANGUAGES C CXX)
set(GGUF_PACK_VERSION "${PROJECT_VERSION}")

find_package(radiance 51 REQUIRED)
if(NOT RADIANCE_ABI_VERSION EQUAL 51)
  message(FATAL_ERROR "this pack is written against Radiance 2.10.1 (plugin ABI 51); the radiance "
                      "found at ${RADIANCE_INCLUDE_DIR} is ABI ${RADIANCE_ABI_VERSION}")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
rad_plugin_defaults()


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
# plugin's calls reach stock's pack_of, which has no q4_K (seen: bonsai17-Q4_K refused as "no stock
# 2.10.1 kernel reads" with K1 compiled in). Every vendored copy binds to itself.
function(pack_bind_local tgt)
  target_link_options(${tgt} PRIVATE -Wl,-Bsymbolic)
  target_compile_definitions(${tgt} PRIVATE GGUF_PACK_VERSION="${GGUF_PACK_VERSION}")
endfunction()

# ---------------------------------------------------------------- gguf_exact (architecture)
# Built against the vendored arch/common headers (vendor/radiance/arch: stock 2.10.1's, with the
# series' part-by-part GGUF linears, Llama 3 rotary scaling and the add_rmsnorm fold; see
# radiance-target.json), which come ahead of the installed ones on the include path.
rad_add_plugin(gguf_exact architectures
  SOURCES ${PACK_SRC}/arch/gguf_exact/gguf_exact.cpp ${PACK_LQ_SOURCES}
  INCLUDES ${PACK_SRC}/vendor/radiance ${PACK_LQ})
target_compile_definitions(gguf_exact PRIVATE RAD_ARCH_HAVE_GGML=1)
pack_bind_local(gguf_exact)
# The engine dlopens plugins RTLD_NOW | RTLD_LOCAL and the rad_* builder functions come from the
# executable, so they stay undefined here; tools/check-symbols.sh checks each one against what the
# stock binaries export (an ABI function stock lacks would fail the load, not this link).

# ---------------------------------------------------------------- ggx_host (host kernels)
# stock libref's GGUF block kernels (vendor/libref/ref_ggml.cpp, unchanged) over K1's libquant, as
# rows for the types stock does not rebuild. libref's flags: -ffp-contract=off (each a*b + c rounds
# twice, as the reference does) and OpenMP over output rows when the toolchain has it.
set(PACK_REF ${PACK_SRC}/vendor/libref)
rad_add_plugin(ggx_host kernels
  SOURCES ${PACK_SRC}/kernels/ggx_host/ggx_rows.cpp ${PACK_REF}/ref_ggml.cpp
          ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp
  INCLUDES ${PACK_LQ} ${PACK_REF})
target_compile_definitions(ggx_host PRIVATE REF_HAVE_GGML=1)
target_compile_options(ggx_host PRIVATE -ffp-contract=off)
pack_bind_local(ggx_host)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ggx_host PRIVATE OpenMP::OpenMP_CXX)
else()
  message(WARNING "ggx_host: no OpenMP -- its rows run single-threaded")
endif()
