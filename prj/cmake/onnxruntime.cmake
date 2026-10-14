cmake_minimum_required(VERSION 3.10)
if(SYNET_USE_BIN)
  set(ORT_DIR ${ROOT_DIR}/3rd/bin/onnxruntime)
  set(ORT_BIN ${ORT_DIR}/bin/intel64/Release)
  set(ORT_INCS 
    ${ORT_DIR}/include ${ORT_DIR}/include/onnxruntime 
    ${ORT_DIR}/include/onnxruntime/core/session 
    ${ORT_DIR}/include/onnxruntime/core/providers/cpu)
  set(ORT_LIBS_IN ${ORT_BIN}/libonnxruntime.so ${ORT_BIN}/libonnxruntime.so.1)
  set(ORT_LIBS ${CMAKE_BINARY_DIR}/libonnxruntime.so)
  add_custom_command(
    OUTPUT ${ORT_LIBS}
    COMMAND ${CMAKE_COMMAND} -E copy ${ORT_LIBS_IN} ${CMAKE_BINARY_DIR})

  add_custom_target(make_ort DEPENDS ${ORT_LIBS})
elseif(SYNET_USE_CONAN_PACKAGES)
  find_package(onnxruntime REQUIRED)
  set(ORT_LIBS onnxruntime::onnxruntime)
  set(ORT_INCS)
else()
  set(ORT_DIR ${ROOT_DIR}/3rd/onnxruntime)
  set(ORT_BIN ${CMAKE_BINARY_DIR}/3rd/onnxruntime)
  set(ORT_ONNX ${ORT_BIN}/_deps/onnx-build)
  set(PB_BIN ${ORT_BIN}/_deps/protobuf-build)

  set(ORT_LIBS ${ORT_BIN}/libonnxruntime.so ${PB_BIN}/libprotobuf.a)
  if(SYNET_ORT_DNNL)
    set(ORT_LIBS ${ORT_LIBS} ${ORT_BIN}/libonnxruntime_providers_dnnl.so ${ORT_BIN}/libonnxruntime_providers_shared.so)
    set(ORT_LIBS ${ORT_LIBS} ${ORT_BIN}/dnnl/install/lib/libdnnl.so.3)
    list(APPEND SYNET_DEFINITIONS -DSYNET_ORT_DNNL_ENABLE)
  endif()

  set(ORT_INCS 
    ${ORT_ONNX} 
    ${ORT_BIN}/_deps/protobuf-src/src 
    ${ORT_DIR}/include ${ORT_DIR}/include/onnxruntime 
    ${ORT_DIR}/include/onnxruntime/core/session 
    ${ORT_DIR}/include/onnxruntime/core/providers/cpu)

  # ONNX Runtime runs its build scripts (gen_def.py) with this interpreter and needs Python 3.10 or newer.
  find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

  set(ORT_BUILD_OPTIONS
    -DCMAKE_BUILD_TYPE="Release"
	-DCMAKE_CXX_FLAGS="-Wno-error=maybe-uninitialized"
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    -DPython_EXECUTABLE=${Python3_EXECUTABLE}
    -DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}
    -Donnxruntime_ENABLE_CPU_FP16_OPS=OFF
    -Donnxruntime_DISABLE_RTTI=OFF
    -Donnxruntime_BUILD_UNIT_TESTS=OFF
    -Donnxruntime_BUILD_SHARED_LIB=ON
    -Donnxruntime_USE_DNNL=${SYNET_ORT_DNNL}
    -Donnxruntime_BUILD_FOR_NATIVE_MACHINE=ON)

  file(MAKE_DIRECTORY ${ORT_BIN})
  add_custom_command(
    OUTPUT ${ORT_LIBS}
    COMMAND cmake ${ORT_DIR}/cmake ${ORT_BUILD_OPTIONS} && $(MAKE)
    COMMAND ${CMAKE_COMMAND} -E copy ${ORT_LIBS} ${CMAKE_BINARY_DIR}
    WORKING_DIRECTORY ${ORT_BIN})

  add_custom_target(make_ort DEPENDS ${ORT_LIBS})
endif()