# The caller supplies one dimension's core and AMReX targets. Test executables
# and CTest names must be unique even in a combined build.
function(pyquokka_abort_test name target scenario expected)
  add_test(NAME ${name}-${suffix}
    COMMAND ${Python_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/assert_abort.py"
      "${expected}" $<TARGET_FILE:${target}> "${scenario}")
  set_tests_properties(${name}-${suffix} PROPERTIES TIMEOUT 40)
endfunction()

function(pyquokka_add_native_tests suffix core amrex_target)
  foreach(test execution_runtime plugin_authoring hydro compiler_contracts
      lifecycle_rules doc_example)
    set(target pyquokka_${test}_test_${suffix})
    add_executable(${target} EXCLUDE_FROM_ALL tests/cpp/test_${test}.cpp)
    target_include_directories(${target} PRIVATE src/common src/compiler src/runtime)
    target_link_libraries(${target} PRIVATE ${core} ${amrex_target})
    # Native tests use assert for checks and callback invocations, even in Release.
    target_compile_options(${target} PRIVATE
      $<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-UNDEBUG>)
    add_dependencies(pyquokka_cpp_tests ${target})
  endforeach()
  # Compile the example in the plugin authoring guide from the page itself.
  set(_page "${CMAKE_CURRENT_SOURCE_DIR}/docs/plugin-authoring.md")
  set(_extract "${CMAKE_CURRENT_SOURCE_DIR}/tests/extract_doc_example.py")
  set(_doc_dir "${CMAKE_CURRENT_BINARY_DIR}/${suffix}/doc_example")
  set(_doc_blocks minmod quokka_kernel views pyquokka_kernel registration)
  list(TRANSFORM _doc_blocks REPLACE "(.+)" "${_doc_dir}/\\1.inc")
  add_custom_command(OUTPUT ${_doc_blocks}
    COMMAND ${Python_EXECUTABLE} "${_extract}" "${_page}" "${_doc_dir}"
    DEPENDS "${_page}" "${_extract}"
    VERBATIM)
  target_sources(pyquokka_doc_example_test_${suffix} PRIVATE ${_doc_blocks})
  target_include_directories(pyquokka_doc_example_test_${suffix} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/${suffix}")
  add_test(NAME doc-example-native-${suffix}
    COMMAND pyquokka_doc_example_test_${suffix})

  set(runtime pyquokka_execution_runtime_test_${suffix})
  set(authoring pyquokka_plugin_authoring_test_${suffix})
  add_test(NAME execution-runtime-native-${suffix} COMMAND ${runtime})
  add_test(NAME source-plugin-authoring-native-${suffix} COMMAND ${authoring})
  add_test(NAME hydro-native-${suffix} COMMAND pyquokka_hydro_test_${suffix})
  add_test(NAME compiler-contracts-native-${suffix} COMMAND pyquokka_compiler_contracts_test_${suffix})
  add_test(NAME lifecycle-rules-native-${suffix} COMMAND pyquokka_lifecycle_rules_test_${suffix})

  pyquokka_abort_test(abort-operator-status ${runtime}
    operator_status "status 17")
  pyquokka_abort_test(abort-operator-exception ${runtime}
    operator_exception "injected native operator exception")
  pyquokka_abort_test(abort-timestep-nan ${runtime}
    timestep_nan "invalid timestep")
  pyquokka_abort_test(abort-borrowed-environment ${runtime}
    borrowed_abort "injected borrowed-environment abort")
  pyquokka_abort_test(abort-invalid-session ${runtime}
    invalid_session "compiled component has no invocation table")
  pyquokka_abort_test(abort-restart-metadata ${runtime}
    restart_metadata "checkpoint contains unknown diagnostic state")
  pyquokka_abort_test(abort-checkpoint-collision ${runtime}
    checkpoint_collision "checkpoint already exists")
  pyquokka_abort_test(abort-plugin-exception ${authoring}
    callback_exception "injected plugin exception")
  set(_expected_unknown_task "unknown task id")
  set(_expected_missing_task "missing task id")
  set(_expected_parameter_kind "parameter kind mismatch")
  set(_expected_diagnostic_state "diagnostic state size mismatch")
  set(_expected_typed_read_component_mismatch
      "invalid typed CellReadView binding")
  set(_expected_typed_flux_component_mismatch
      "invalid typed FaceFluxView binding")
  set(_expected_typed_read_box_mismatch
      "typed read views must share one valid box")
  set(_expected_typed_flux_box_mismatch
      "typed flux views must match the valid box faces")
  set(_expected_typed_source_box_mismatch
      "typed source views must match the valid box")
  foreach(_scenario unknown_task missing_task parameter_kind diagnostic_state
      typed_read_component_mismatch typed_flux_component_mismatch
      typed_read_box_mismatch typed_flux_box_mismatch
      typed_source_box_mismatch)
    pyquokka_abort_test(abort-plugin-${_scenario} ${authoring}
      ${_scenario} "${_expected_${_scenario}}")
  endforeach()
  add_test(NAME borrowed-environment-restoration-${suffix}
    COMMAND ${runtime} borrowed_restore)
  # One rank: the opt-in policy throws FatalError and the test exits cleanly.
  add_test(NAME raise-policy-serial-${suffix}
    COMMAND ${runtime} raise_policy)

  set(_expected_operator_status "rank 1, status 17")
  set(_expected_operator_exception "injected native operator exception")
  set(_expected_timestep_nan "invalid timestep")
  set(_expected_borrowed_abort "injected borrowed-environment abort")
  # Two ranks: the same opt-in policy must still abort the job.
  set(_expected_raise_policy "injected raise-policy failure")
  foreach(_scenario operator_status operator_exception timestep_nan borrowed_abort
      raise_policy)
    add_test(NAME abort-mpi-${_scenario}-${suffix}
      COMMAND ${Python_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/assert_abort.py"
        "${_expected_${_scenario}}" ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 --
        $<TARGET_FILE:${runtime}> ${_scenario})
    set_tests_properties(abort-mpi-${_scenario}-${suffix} PROPERTIES TIMEOUT 40)
  endforeach()

  pyquokka_abort_test(abort-unsynchronized-read ${runtime}
    unsynchronized_read "hierarchy read precedes AMR synchronization")

  pyquokka_abort_test(abort-audit-footprint-overread ${runtime}
    audit_footprint_overread "produced non-finite flux")
  pyquokka_abort_test(abort-audit-timestep-overread ${runtime}
    audit_timestep_overread "invalid timestep")
  pyquokka_abort_test(abort-audit-unwritten-flux ${runtime}
    audit_unwritten_flux "produced non-finite flux")
  pyquokka_abort_test(abort-audit-unfilled-family ${runtime}
    audit_unfilled_family "produced non-finite flux")
  pyquokka_abort_test(abort-family-parameter-tag-mismatch ${runtime}
    family_parameter_tag_mismatch "family parameter tag or kind mismatch")
  pyquokka_abort_test(abort-audit-unwritten-source ${runtime}
    audit_unwritten_source "produced non-finite local source")
  pyquokka_abort_test(abort-audit-undeclared-flux-write ${runtime}
    audit_undeclared_flux_write "wrote undeclared flux component 1")
  pyquokka_abort_test(abort-audit-undeclared-source-write ${runtime}
    audit_undeclared_source_write "wrote undeclared local source component 1")
  pyquokka_abort_test(abort-audit-stage-time-mismatch ${runtime}
    audit_stage_time_mismatch "mismatched stage-time level")
  pyquokka_abort_test(abort-stale-hierarchy-epoch ${runtime}
    stale_hierarchy_epoch "synchronized hierarchy view epoch is stale")

  string(REGEX REPLACE "d$" "" _dim "${suffix}")
  add_test(NAME zero-overhead-codegen-${suffix}
    COMMAND ${Python_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_zero_overhead.py"
      "${CMAKE_CXX_COMPILER}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/zero_overhead_kernel.cpp"
      "${_dim}"
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "$<TARGET_PROPERTY:${amrex_target},INTERFACE_INCLUDE_DIRECTORIES>")
  set_tests_properties(zero-overhead-codegen-${suffix} PROPERTIES TIMEOUT 40)

  add_test(NAME stencil-offset-compile-fail-${suffix}
    COMMAND ${Python_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_stencil_offsets.py"
      "${CMAKE_CXX_COMPILER}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/stencil_offset_cases.cpp"
      "${_dim}"
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_BINARY_DIR}/${suffix}/generated/include"
      "$<TARGET_PROPERTY:${amrex_target},INTERFACE_INCLUDE_DIRECTORIES>")
  set_tests_properties(stencil-offset-compile-fail-${suffix}
    PROPERTIES TIMEOUT 120)
endfunction()
