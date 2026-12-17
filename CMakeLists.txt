# pack/ -- the GGUF exact lane as an out-of-tree plugin set for UNMODIFIED stock Radiance 2.10.1
# (plugin ABI 51), the way keptn42/radiance-ktq ships KTQ. Trial build (GGUF-DESIGN.md, appendix C).
#
# Built against an installed radiance prefix only, never against this tree's sources (the copies
# under vendor/ are listed in radiance-target.json with the upstream file each one came from):
#
#   cmake -S pack -B build -G Ninja -DCMAKE_PREFIX_PATH=<radiance prefix>   # e.g. /opt/radiance
#   cmake --build build
#
# The stock image's /opt/radiance is such a prefix (abi/ and arch/common/ headers,
# lib/cmake/radiance). build/radiance_home/ is then a plugin directory to put ahead of the image's:
#
#   docker run -v $PWD/build/radiance_home:/plugins:ro \
#       -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance stilldeadcode/radiance:2.10.1 ...
#
# What it holds today: one architecture plugin, gguf_exact (llama and qwen3 GGUFs from their
# blocks, arch/gguf_exact/gguf_exact.cpp), and one host kernel library, ggx_host (the four GGUF block
# ops for the block types stock cannot rebuild, kernels/ggx_host). Host code only; no device kernel
# library and no quantiser yet.
cmake_minimum_required(VERSION 3.21)
project(radiance_gguf_pack LANGUAGES C CXX)

find_package(radiance 51 REQUIRED)
if(NOT RADIANCE_ABI_VERSION EQUAL 51)
  message(FATAL_ERROR "this pack is written against Radiance 2.10.1 (plugin ABI 51); the radiance "
                      "found at ${RADIANCE_INCLUDE_DIR} is ABI ${RADIANCE_ABI_VERSION}")
endif()
rad_plugin_defaults()

# libquant's GGUF block definitions (plane kinds, unpack and pack, dequantisation) as the series'
# K1 has them (48b1f031: pack and dequant for every llama.cpp block type), compiled into each plugin
# that names a weight's GGUF type, as the tree's rad_add_arch_ggml_plugin compiles them into
# deepseek41 and nemotronh. Nothing is linked: the ABI headers stay the whole contract with the
# engine. The plane layout of the types stock imports is unchanged by K1, so a container stock
# rad-convert wrote reads the same through either copy.
set(PACK_LQ ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant)
set(PACK_LQ_SOURCES ${PACK_LQ}/lq_ggml_planes.cpp ${PACK_LQ}/lq_ggml_tables.cpp)

rad_add_plugin(gguf_exact architectures
  SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/arch/gguf_exact/gguf_exact.cpp ${PACK_LQ_SOURCES}
  INCLUDES ${PACK_LQ})
target_compile_definitions(gguf_exact PRIVATE RAD_ARCH_HAVE_GGML=1)
# -Bsymbolic: the stock executables export libquant's lq::ggml::{plane_kind, pack_of, dequant_of,
# encoding_of, write_shared, f16_to_f32} (nm -D on radiance and rad-convert), and an executable's
# exported definition interposes on a dlopened library's own. Without it this plugin's calls reach
# stock's pack_of, which has no q4_K, and ggml_type_of names no K1 type (seen: bonsai17-Q4_K refused
# as "no stock 2.10.1 kernel reads" with K1 compiled in). Every vendored copy binds to itself.
target_link_options(gguf_exact PRIVATE -Wl,-Bsymbolic)
# The engine dlopens plugins RTLD_NOW | RTLD_LOCAL and the rad_* builder functions come from the
# executable, so they stay undefined here; tools/check-symbols.sh checks each one against what the
# stock binaries export (an ABI function stock lacks would fail the load, not this link).

# ggx_host: stock libref's GGUF block kernels (vendor/libref/ref_ggml.cpp, unchanged) over K1's
# libquant, as rows for the types stock does not rebuild. libref's flags: -ffp-contract=off (each
# a*b + c rounds twice, as the reference does) and OpenMP over output rows when the toolchain has it.
set(PACK_REF ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libref)
rad_add_plugin(ggx_host kernels
  SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernels/ggx_host/ggx_rows.cpp ${PACK_REF}/ref_ggml.cpp
          ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp
  INCLUDES ${PACK_LQ} ${PACK_REF})
target_compile_definitions(ggx_host PRIVATE REF_HAVE_GGML=1)
target_compile_options(ggx_host PRIVATE -ffp-contract=off)
target_link_options(ggx_host PRIVATE -Wl,-Bsymbolic)   # see gguf_exact above
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ggx_host PRIVATE OpenMP::OpenMP_CXX)
else()
  message(WARNING "ggx_host: no OpenMP -- its rows run single-threaded")
endif()
