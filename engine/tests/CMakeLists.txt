# Cross-lane CTest link fixups for PR #19 C++17 tests (invoked from engine/CMakeLists.txt).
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
