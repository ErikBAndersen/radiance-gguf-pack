# SPDX-License-Identifier: Apache-2.0
# The pack's host tests (ctest -L host). None needs a card, a model or the engine's sources.
get_filename_component(PACK_SDK_BIN "${RADIANCE_INCLUDE_DIR}/../../bin" ABSOLUTE)

# Every engine symbol a plugin leaves undefined is exported by each stock binary that loads it
# (the engine dlopens plugins RTLD_NOW | RTLD_LOCAL), and nothing else is left unresolved.
foreach(p gguf_exact gguf_exact_qwen4 ggx_host ggx_r4d ggx_import)
  if(TARGET ${p})
    add_test(NAME check_symbols_${p}
             COMMAND sh ${PACK_SRC}/tools/check-symbols.sh $<TARGET_FILE:${p}>
                     ${PACK_SDK_BIN}/radiance ${PACK_SDK_BIN}/rad-convert ${PACK_SDK_BIN}/rad-info)
    set_tests_properties(check_symbols_${p} PROPERTIES LABELS "host")
  endif()
endforeach()

# The converter wrapper: its GGUF reader, the importer rule, the refusals (small GGUFs written by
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
  # stock's tools link FFmpeg: tools/build.sh puts the image's copy here
  if(EXISTS ${PACK_SDK_BIN}/../lib/media)
    set_tests_properties(ggx_convert PROPERTIES ENVIRONMENT "LD_LIBRARY_PATH=${PACK_SDK_BIN}/../lib/media")
  endif()
else()
  message(WARNING "no python3 or no rad-convert in the SDK: the conversion test is not built")
endif()

# gguf_exact_qwen4's graph over the fake engine of Radiance's own tests (tests/arch_fakes.h), which
# the SDK does not carry: built only where GGUF_PACK_RADIANCE_SRC names a 2.14.0 source checkout.
set(GGUF_PACK_RADIANCE_SRC "" CACHE PATH "a Radiance 2.14.0 source tree, for the graph lint tests")
if(GGUF_PACK_RADIANCE_SRC)
  add_executable(qwen4_graph_test ${PACK_SRC}/tests/graph/qwen4_graph_test.cpp
                 ${PACK_LQ_SOURCES} ${PACK_LQ}/lq_ggml_dequant.cpp)
  target_include_directories(qwen4_graph_test PRIVATE ${PACK_SRC}/vendor/radiance ${PACK_LQ}
    ${PACK_SRC}/arch/gguf_exact_qwen4 ${GGUF_PACK_RADIANCE_SRC}/tests ${GGUF_PACK_RADIANCE_SRC}/core
    ${RADIANCE_INCLUDE_DIR}/arch)
  target_compile_definitions(qwen4_graph_test PRIVATE RAD_ARCH_HAVE_GGML=1)
  target_link_libraries(qwen4_graph_test PRIVATE radiance::abi ${CMAKE_DL_LIBS} pthread)
  # the fake engine reads the op schemas and rows of the stock plugins under RADIANCE_HOME
  add_test(NAME qwen4_graph COMMAND qwen4_graph_test WORKING_DIRECTORY ${GGUF_PACK_RADIANCE_SRC})
  set_tests_properties(qwen4_graph PROPERTIES LABELS "host" TIMEOUT 900
    ENVIRONMENT "RADIANCE_HOME=${RADIANCE_HOME}")
endif()

# ---------------------------------------------------------------- the kernels on a host emulator
# tests/r4d_emu runs the vendored GGUF block kernels on the host: a SIMT emulator (each GPU thread a
# fiber; emu/hip supplies the HIP names). ctest -L emu, minutes. Needs clang and x86-64.
#   ds41mr  the multi-row decode form against the single-row kernel, byte for byte
#   q4kw    Q4_K at M <= 48 on the bf16 WMMA: a double sum over the reference's values, every row alike
#           at every M, the declines, the crossover, RADIANCE_GG_Q4K_WMMA's values
#   ggwm    Q4_K prefill: recorded bytes, every form alike, the RADIANCE_GG_Q4K_WM_MT rule
#   ggall   every block type through the rows' launches, within the bounds of a double sum; with the
#           wide-window paths and the one-row GEMV off, the bytes of the series' kernel
#           (golden_ggall.txt, recorded from gguf-2.13.0's own units on this emulator).
#   ops     ggx_ops.hip's two rows and the host library's, against their definitions
# r4d_ggml_wmma.hip is not compiled here (it uses types the emulator does not have); its launches are
# stubbed to decline, so ggall covers the kernels behind it and not that unit.
if(GGUF_PACK_HIP AND CMAKE_HIP_COMPILER_ID MATCHES "Clang" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(_emu ${CMAKE_CURRENT_SOURCE_DIR}/r4d_emu)
  set(_obj ${CMAKE_CURRENT_BINARY_DIR}/r4d_emu_obj)
  file(MAKE_DIRECTORY ${_obj})
  get_target_property(_abi radiance::abi INTERFACE_INCLUDE_DIRECTORIES)
  set(_emu_flags -std=c++20 -O2 -ffp-contract=off -Wno-psabi -DR4D_HAVE_GGML=1 -I${_emu}/emu -I${_emu}
      -I${PACK_R4D} -I${PACK_LQ})
  foreach(i ${_abi})
    list(APPEND _emu_flags -I${i})
  endforeach()
  function(emu_object src stem)
    add_custom_command(OUTPUT ${_obj}/${stem}.o
      COMMAND ${CMAKE_HIP_COMPILER} ${_emu_flags} -MD -MF ${_obj}/${stem}.o.d -x c++ -c ${src} -o ${_obj}/${stem}.o
      DEPENDS ${src} DEPFILE ${_obj}/${stem}.o.d COMMENT "Building emulator object ${stem}" VERBATIM)
  endfunction()
  function(emu_test name)          # emu_test(NAME stem...)
    set(o ${_obj}/emu.o)
    foreach(s ${ARGN})
      list(APPEND o ${_obj}/${s}.o)
    endforeach()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/r4d_emu_${name}
      COMMAND ${CMAKE_HIP_COMPILER} ${o} -ldl -o ${CMAKE_CURRENT_BINARY_DIR}/r4d_emu_${name}
      DEPENDS ${o} VERBATIM)
    add_custom_target(r4d_emu_${name}_build ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/r4d_emu_${name})
  endfunction()
  function(emu_run name exe env)   # emu_run(NAME EXE "ENV=.." args...)
    add_test(NAME r4d_emu_${name} COMMAND ${CMAKE_CURRENT_BINARY_DIR}/r4d_emu_${exe} ${ARGN})
    set_tests_properties(r4d_emu_${name} PROPERTIES LABELS "emu" TIMEOUT 1800 ENVIRONMENT "${env}")
  endfunction()
  emu_object(${_emu}/emu/emu.cpp emu)
  foreach(t ds41mr q4kw ggwm ggall)
    emu_object(${_emu}/test_${t}.cpp test_${t})
  endforeach()
  foreach(u r4d_ds41_ggml r4d_ds41_ggml_mr r4d_ggml_k1 r4d_ggml_q4kw)
    emu_object(${PACK_R4D}/${u}.hip ${u})
  endforeach()
  foreach(u lq_ggml_dequant lq_ggml_planes lq_ggml_tables)
    emu_object(${PACK_LQ}/${u}.cpp ${u})
  endforeach()
  emu_test(ds41mr test_ds41mr r4d_ggml_k1)
  emu_test(q4kw test_q4kw)
  emu_test(ggwm test_ggwm)
  emu_test(ggall test_ggall r4d_ds41_ggml r4d_ds41_ggml_mr r4d_ggml_k1 r4d_ggml_q4kw
           lq_ggml_dequant lq_ggml_planes lq_ggml_tables)
  emu_object(${_emu}/test_ops.cpp test_ops)
  emu_object(${PACK_SRC}/kernels/ggx_r4d/ggx_ops.hip ggx_ops)
  emu_test(ops test_ops ggx_ops)
  emu_run(ops ops "" $<TARGET_FILE:ggx_host>)
  set_tests_properties(r4d_emu_ops PROPERTIES LABELS "host;emu")
  emu_run(ds41mr ds41mr "" quick)
  emu_run(q4kw q4kw "" quick)
  emu_run(q4kw_env_on q4kw "RADIANCE_GG_Q4K_WMMA=" env expect=on)
  emu_run(q4kw_env_off q4kw "RADIANCE_GG_Q4K_WMMA=0" env expect=off)
  emu_run(q4kw_env_all q4kw "RADIANCE_GG_Q4K_WMMA=2" env expect=all)
  emu_run(q4kw_env_unknown q4kw "RADIANCE_GG_Q4K_WMMA=yes" env expect=on)
  emu_run(ggwm ggwm "")
  emu_run(ggwm_rule ggwm "RADIANCE_GG_Q4K_WM_MT=" rule expect=4,3,3)
  emu_run(ggwm_rule_mt3 ggwm "RADIANCE_GG_Q4K_WM_MT=3" rule expect=3,3,3)
  emu_run(ggwm_rule_unknown ggwm "RADIANCE_GG_Q4K_WM_MT=5" rule expect=4,3,3)
  emu_run(ggall ggall "")
  emu_run(ggall_series_bits ggall "RADIANCE_GG_Q4K_WMMA=0;RADIANCE_GG_Q4K_WM_MT=3;R4D_GG_K1=0"
          check ${_emu}/golden_ggall.txt)
endif()
