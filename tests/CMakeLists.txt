# SPDX-License-Identifier: Apache-2.0
# The pack's host tests (ctest -L host). None needs a card, a model or the engine's sources.
get_filename_component(PACK_SDK_BIN "${RADIANCE_INCLUDE_DIR}/../../bin" ABSOLUTE)

# Every engine symbol a plugin leaves undefined is exported by each stock binary that loads it
# (the engine dlopens plugins RTLD_NOW | RTLD_LOCAL), and nothing else is left unresolved.
foreach(p gguf_exact ggx_host ggx_r4d ggx_import)
  if(TARGET ${p})
    add_test(NAME check_symbols_${p}
             COMMAND sh ${PACK_SRC}/tools/check-symbols.sh $<TARGET_FILE:${p}>
                     ${PACK_SDK_BIN}/radiance ${PACK_SDK_BIN}/rad-convert ${PACK_SDK_BIN}/rad-info)
    set_tests_properties(check_symbols_${p} PROPERTIES LABELS "host")
  endif()
endforeach()

# The converter wrapper: its GGUF reader, the Llama 3 recovery, the refusals (small GGUFs written by
# the test; standard library only).
find_package(Python3 3.8 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME gguf_exact_convert
           COMMAND ${Python3_EXECUTABLE} -I -B ${PACK_SRC}/tests/test_gguf_exact_convert.py)
  set_tests_properties(gguf_exact_convert PROPERTIES LABELS "host")
  # The kernel libraries' tables, loaded with dlopen: names, ops, domains, ggx_r4d's chain rule.
  set(_libs "")
  foreach(p ggx_r4d ggx_host)
    if(TARGET ${p})
      list(APPEND _libs $<TARGET_FILE:${p}>)
    endif()
  endforeach()
  add_test(NAME kernel_rows
           COMMAND ${Python3_EXECUTABLE} -I -B ${PACK_SRC}/tests/test_kernel_rows.py
                   ${GGUF_PACK_VERSION} ${_libs})
  set_tests_properties(kernel_rows PROPERTIES LABELS "host")
else()
  message(WARNING "no python3: the wrapper and kernel-table tests are not built")
endif()

# The importer quantiser, driven as rad-convert drives a quantiser, on a GGUF the test writes: for
# every block type the planes it writes pack back to the file's bytes; the names gguf_exact
# declares; what is declined and what is refused. Linked with the pack's libquant, like the plugin.
add_executable(ggx_import_test ${PACK_SRC}/tests/ggx_import_test.cpp
               ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp)
target_include_directories(ggx_import_test PRIVATE ${PACK_SRC}/quant/ggx_import ${PACK_LQ})
target_compile_options(ggx_import_test PRIVATE -ffp-contract=off -fno-fast-math)
target_link_libraries(ggx_import_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
add_test(NAME ggx_import COMMAND ggx_import_test $<TARGET_FILE:ggx_import>)
set_tests_properties(ggx_import PROPERTIES LABELS "host")

# Stock rad-convert with the pack: a small llama GGUF of every block type the importer writes is
# converted through tools/gguf-exact-convert.py, and every weight `ggx` wrote is held, byte for
# byte, to the GGUF's blocks; a file of the types stock imports by itself gives the same planes
# with and without the importer; a rule naming another file is refused.
if(Python3_Interpreter_FOUND AND EXISTS ${PACK_SDK_BIN}/rad-convert)
  add_test(NAME ggx_convert
           COMMAND ${Python3_EXECUTABLE} -I -B ${PACK_SRC}/tests/test_ggx_convert.py
                   $<TARGET_FILE:ggx_import_test> ${PACK_SDK_BIN}/rad-convert
                   ${RAD_PLUGIN_OUT}:${RADIANCE_HOME})
  set_tests_properties(ggx_convert PROPERTIES LABELS "host" TIMEOUT 900)
else()
  message(WARNING "no python3 or no rad-convert in the SDK: the conversion test is not built")
endif()
