# Cross-lane CTest link fixups and Wave 2 C++17 test registration (invoked from engine/CMakeLists.txt).
find_package(Threads REQUIRED)

if(TARGET pr19_lane03_quant_kld_test)
  target_sources(pr19_lane03_quant_kld_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/artifact/dequant.cpp"
  )
  if(TARGET strata_quant)
    target_link_libraries(pr19_lane03_quant_kld_test PRIVATE strata_quant)
  else()
    target_sources(pr19_lane03_quant_kld_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/dispatch.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/selfcheck.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/types.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/isa.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/dot_generic.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/act_ref.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant/dequant.cpp"
    )
  endif()
endif()

# PR #19 Wave 2 standalone C++17 tests
foreach(_w2_test IN ITEMS
  pr19_w2_prefill_splitk_test
  pr19_w2_qsa_flash_test
  pr19_w2_sampler_rope_test
  pr19_w2_moe_kernels_test
  pr19_w2_common_dedup_test
  pr19_w2_zero_kld_pack_test
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_w2_test}.cpp" AND NOT TARGET ${_w2_test})
    add_executable(${_w2_test} "${CMAKE_CURRENT_SOURCE_DIR}/${_w2_test}.cpp")
    target_include_directories(${_w2_test} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../include"
      "${CMAKE_CURRENT_SOURCE_DIR}/../include/strata/core"
    )
    target_compile_features(${_w2_test} PRIVATE cxx_std_17)
    set_target_properties(${_w2_test} PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_definitions(${_w2_test} PRIVATE $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
    target_compile_options(${_w2_test} PRIVATE
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8;/permissive->
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<BOOL:${MSVC}>>:/W4;/utf-8>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall;-Wextra>
    )
    target_link_libraries(${_w2_test} PRIVATE Threads::Threads)
    add_test(NAME ${_w2_test} COMMAND ${_w2_test})
  endif()
endforeach()

# Wave 2 linked C++17 tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_session_verify_test.cpp" AND NOT TARGET pr19_w2_session_verify_test)
  add_executable(pr19_w2_session_verify_test
    "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_session_verify_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/core/conversation_memory.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/platform/memory.cpp"
  )
  target_include_directories(pr19_w2_session_verify_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
  target_compile_features(pr19_w2_session_verify_test PRIVATE cxx_std_17)
  set_target_properties(pr19_w2_session_verify_test PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_definitions(pr19_w2_session_verify_test PRIVATE $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
  target_link_libraries(pr19_w2_session_verify_test PRIVATE Threads::Threads)
  add_test(NAME pr19_w2_session_verify_test COMMAND pr19_w2_session_verify_test)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_reader_ple_test.cpp" AND NOT TARGET pr19_w2_reader_ple_test)
  if(TARGET strata_zstd_dec OR (STRATA_HY4_ZSTD_LIBRARY))
    add_executable(pr19_w2_reader_ple_test
      "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_reader_ple_test.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/ngram/ple_reader.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/platform/direct_file.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/../src/artifact/strata_reader.cpp"
    )
    target_include_directories(pr19_w2_reader_ple_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    target_compile_features(pr19_w2_reader_ple_test PRIVATE cxx_std_17)
    set_target_properties(pr19_w2_reader_ple_test PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_definitions(pr19_w2_reader_ple_test PRIVATE $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
    target_link_libraries(pr19_w2_reader_ple_test PRIVATE Threads::Threads)
    if(TARGET strata_zstd_dec)
      target_link_libraries(pr19_w2_reader_ple_test PRIVATE strata_zstd_dec)
    elseif(STRATA_HY4_ZSTD_LIBRARY)
      target_link_libraries(pr19_w2_reader_ple_test PRIVATE "${STRATA_HY4_ZSTD_LIBRARY}")
    endif()
    add_test(NAME pr19_w2_reader_ple_test COMMAND pr19_w2_reader_ple_test)
  endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_zen5_quant_test.cpp" AND TARGET strata_quant AND NOT TARGET pr19_w2_zen5_quant_test)
  add_executable(pr19_w2_zen5_quant_test
    "${CMAKE_CURRENT_SOURCE_DIR}/pr19_w2_zen5_quant_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/tq_avx512.cpp"
  )
  target_include_directories(pr19_w2_zen5_quant_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/quant"
  )
  target_compile_features(pr19_w2_zen5_quant_test PRIVATE cxx_std_17)
  set_target_properties(pr19_w2_zen5_quant_test PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_definitions(pr19_w2_zen5_quant_test PRIVATE $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
  if(STRATA_CPU_X86 AND NOT MSVC)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/tq_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mf16c;-mfma")
  elseif(STRATA_CPU_X86 AND MSVC)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels/cpu/tq_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  endif()
  target_link_libraries(pr19_w2_zen5_quant_test PRIVATE strata_quant Threads::Threads)
  add_test(NAME pr19_w2_zen5_quant_test COMMAND pr19_w2_zen5_quant_test)
endif()
