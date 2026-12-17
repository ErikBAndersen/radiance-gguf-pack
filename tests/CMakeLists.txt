# SPDX-License-Identifier: Apache-2.0
# The pack's host tests (ctest -L host). None needs a card, a model or the engine's sources.
get_filename_component(PACK_SDK_BIN "${RADIANCE_INCLUDE_DIR}/../../bin" ABSOLUTE)

# Every engine symbol a plugin leaves undefined is exported by each stock binary that loads it
# (the engine dlopens plugins RTLD_NOW | RTLD_LOCAL), and nothing else is left unresolved.
foreach(p gguf_exact ggx_host ggx_r4d)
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
