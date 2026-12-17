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
# blocks, arch/gguf_exact/gguf_exact.cpp). Host code only; no kernel library and no quantiser yet.
cmake_minimum_required(VERSION 3.21)
project(radiance_gguf_pack LANGUAGES C CXX)

find_package(radiance 51 REQUIRED)
if(NOT RADIANCE_ABI_VERSION EQUAL 51)
  message(FATAL_ERROR "this pack is written against Radiance 2.10.1 (plugin ABI 51); the radiance "
                      "found at ${RADIANCE_INCLUDE_DIR} is ABI ${RADIANCE_ABI_VERSION}")
endif()
rad_plugin_defaults()

# libquant's GGUF block definitions (plane kinds, unpack and pack), compiled into each plugin that
# names a weight's GGUF type, as the tree's rad_add_arch_ggml_plugin compiles them into deepseek41
# and nemotronh. Nothing is linked: the ABI headers stay the whole contract with the engine.
set(PACK_LQ ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant)
set(PACK_LQ_SOURCES ${PACK_LQ}/lq_ggml_planes.cpp ${PACK_LQ}/lq_ggml_tables.cpp)

rad_add_plugin(gguf_exact architectures
  SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/arch/gguf_exact/gguf_exact.cpp ${PACK_LQ_SOURCES}
  INCLUDES ${PACK_LQ})
target_compile_definitions(gguf_exact PRIVATE RAD_ARCH_HAVE_GGML=1)
# The engine dlopens plugins RTLD_NOW | RTLD_LOCAL and the rad_* builder functions come from the
# executable, so they stay undefined here; tools/check-symbols.sh checks each one against what the
# stock binaries export (an ABI function stock lacks would fail the load, not this link).
