cmake_minimum_required(VERSION 3.25)

# Single-source-of-truth version from repository root VERSION (supports SemVer + prerelease, e.g. 0.2.0-rc.1)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" KUSEU_VERSION_RAW)
string(STRIP "${KUSEU_VERSION_RAW}" KUSEU_VERSION_FULL)
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" KUSEU_VERSION_NUMERIC "${KUSEU_VERSION_FULL}")
if(NOT KUSEU_VERSION_NUMERIC)
  message(FATAL_ERROR "Invalid VERSION file content: '${KUSEU_VERSION_FULL}' (expected MAJOR.MINOR.PATCH[-prerelease])")
endif()

execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE KUSEU_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(NOT KUSEU_GIT_SHA)
  set(KUSEU_GIT_SHA "unknown")
endif()

project(ku-seu VERSION ${KUSEU_VERSION_NUMERIC} LANGUAGES C CXX OBJCXX)
add_compile_definitions(
  KUSEU_VERSION_STRING="${KUSEU_VERSION_FULL}"
  KUSEU_GIT_SHA="${KUSEU_GIT_SHA}"
)
message(STATUS "ku-seu version: ${KUSEU_VERSION_FULL} (${KUSEU_GIT_SHA}, CMake numeric: ${PROJECT_VERSION})")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KUSEU_BUILD_VST3 "Build native VST3 plugin (requires Steinberg vst3sdk)" ON)
option(KUSEU_BUILD_TOOLS "Build CLI tools, tests, and ANE hardware probes" ON)
set(KUSEU_CHANNEL "stable" CACHE STRING "Release channel: stable or dev (dev uses isolated FUID, bundle name & port 59991)")
set_property(CACHE KUSEU_CHANNEL PROPERTY STRINGS stable dev)

if(KUSEU_CHANNEL STREQUAL "dev")
  set(KUSEU_IS_DEV 1)
  set(KUSEU_BUNDLE_NAME "ku-seu-dev")
  set(KUSEU_DISPLAY_NAME "ku-seu (Dev)")
  set(KUSEU_BUNDLE_ID "com.kuseu.vst3.dev")
  set(KUSEU_AGENT_PORT 59991)
else()
  set(KUSEU_IS_DEV 0)
  set(KUSEU_BUNDLE_NAME "ku-seu")
  set(KUSEU_DISPLAY_NAME "ku-seu")
  set(KUSEU_BUNDLE_ID "com.kuseu.vst3")
  set(KUSEU_AGENT_PORT 59990)
endif()

add_compile_definitions(
  KUSEU_IS_DEV=${KUSEU_IS_DEV}
  KUSEU_CHANNEL_STRING="${KUSEU_CHANNEL}"
  KUSEU_DISPLAY_NAME="${KUSEU_DISPLAY_NAME}"
  KUSEU_DEFAULT_AGENT_PORT=${KUSEU_AGENT_PORT}
)
message(STATUS "ku-seu channel: ${KUSEU_CHANNEL} (bundle=${KUSEU_BUNDLE_NAME}.vst3, id=${KUSEU_BUNDLE_ID}, port=${KUSEU_AGENT_PORT})")

# Detect Homebrew ONNX Runtime C++ SDK for full in-process OpenUtau-parity DiffSinger
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS /opt/homebrew/include/onnxruntime /usr/local/include/onnxruntime
)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  HINTS /opt/homebrew/lib /usr/local/lib
)
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  message(STATUS "Found ONNX Runtime C++ SDK: ${ONNXRUNTIME_LIBRARY}")
  set(KUSEU_HAS_ONNXRUNTIME TRUE)
else()
  message(WARNING "ONNX Runtime C++ SDK not found; FullDiffSingerEngine will build in ANE-only mode.")
  set(KUSEU_HAS_ONNXRUNTIME FALSE)
endif()

# ---------------------------------------------------------------------------
# 1. kuseu_ane: Direct Apple Neural Engine runtime (_ANEInMemoryModel + MIL)
# ---------------------------------------------------------------------------
add_library(kuseu_ane STATIC
  src/ane/src/ane_runtime.mm
)
target_include_directories(kuseu_ane PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ane/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/include
)
target_compile_options(kuseu_ane PRIVATE -fobjc-arc -O3 -Wall -Wextra)
target_link_libraries(kuseu_ane PUBLIC
  "-framework Foundation"
  "-framework IOSurface"
  "-framework Accelerate"
)

# ---------------------------------------------------------------------------
# 2. kuseu_dsp: Lock-free audio buffers, Accelerate NSF source & WAV I/O
# ---------------------------------------------------------------------------
add_library(kuseu_dsp INTERFACE)
target_include_directories(kuseu_dsp INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/include
)

# ---------------------------------------------------------------------------
# 3. kuseu_ds: OpenUtau-parity DiffSinger voicebank, phonemizer, ANE & ORT engine
# ---------------------------------------------------------------------------
add_library(kuseu_ds STATIC
  src/diffsinger/src/voicebank.cpp
  src/diffsinger/src/ane_vocoder.cpp
  src/diffsinger/src/ane_acoustic.cpp
  src/diffsinger/src/ustx.cpp
  src/diffsinger/src/full_engine.cpp
  src/diffsinger/src/hifisampler.cpp
  src/diffsinger/src/vocal_import.cpp
  src/diffsinger/src/choir_engine.cpp
)
target_include_directories(kuseu_ds PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/diffsinger/include
)
target_link_libraries(kuseu_ds PUBLIC
  kuseu_ane
  kuseu_dsp
)
if(KUSEU_HAS_ONNXRUNTIME)
  target_compile_definitions(kuseu_ds PUBLIC KUSEU_HAS_ONNXRUNTIME=1)
  target_include_directories(kuseu_ds PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(kuseu_ds PUBLIC ${ONNXRUNTIME_LIBRARY})
endif()
target_compile_options(kuseu_ds PRIVATE -O3 -Wall -Wextra)

# ---------------------------------------------------------------------------
# 4. kuseu_agent: Embedded HTTP/JSON Agentic Phoneme & Render Control Server
# ---------------------------------------------------------------------------
add_library(kuseu_agent STATIC
  src/agent/src/agent_server.cpp
)
target_include_directories(kuseu_agent PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/agent/include
)
target_link_libraries(kuseu_agent PUBLIC
  kuseu_ds
  kuseu_dsp
)
target_compile_options(kuseu_agent PRIVATE -O3 -Wall -Wextra)

# ---------------------------------------------------------------------------
# 5. CLI Tools & Automated Test Suite
# ---------------------------------------------------------------------------
if(KUSEU_BUILD_TOOLS)
  add_executable(kuseu_ane_probe tools/ane_probe/main.cpp)
  target_link_libraries(kuseu_ane_probe PRIVATE kuseu_ane kuseu_ds)
  target_compile_options(kuseu_ane_probe PRIVATE -O3 -Wall -Wextra)

  add_executable(kuseu_vocoder_bench tools/vocoder_bench/main.cpp)
  target_link_libraries(kuseu_vocoder_bench PRIVATE kuseu_ane kuseu_dsp)
  target_compile_options(kuseu_vocoder_bench PRIVATE -O3 -Wall -Wextra)

  add_executable(kuseu_synth tools/synth_cli/main.cpp)
  target_link_libraries(kuseu_synth PRIVATE kuseu_ds kuseu_ane kuseu_dsp)
  target_compile_options(kuseu_synth PRIVATE -O3 -Wall -Wextra)

  add_executable(kuseu_acoustic_bench tools/acoustic_bench/main.cpp)
  target_link_libraries(kuseu_acoustic_bench PRIVATE kuseu_ane)
  target_compile_options(kuseu_acoustic_bench PRIVATE -O3 -Wall -Wextra)

  add_executable(kuseu-cli tools/kuseu_cli/main.cpp)
  target_compile_options(kuseu-cli PRIVATE -O3 -Wall -Wextra)

  add_executable(kuseu_tests tools/kuseu_tests/main.cpp)
  target_link_libraries(kuseu_tests PRIVATE kuseu_agent kuseu_ds kuseu_ane kuseu_dsp)
  target_compile_options(kuseu_tests PRIVATE -O3 -Wall -Wextra)

  enable_testing()
  add_test(NAME kuseu_unit_tests COMMAND kuseu_tests --unit)
endif()

# ---------------------------------------------------------------------------
# 6. Native In-Process VST3 Plugin + Standalone Metal UI Preview
# ---------------------------------------------------------------------------
if(KUSEU_BUILD_VST3)
  if(NOT DEFINED VST3_SDK_ROOT)
    set(VST3_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ref/vst3sdk")
  endif()
  if(EXISTS "${VST3_SDK_ROOT}/CMakeLists.txt")
    set(SMTG_ENABLE_VST3_PLUGIN_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SMTG_ENABLE_VST3_HOSTING_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SMTG_ENABLE_VSTGUI_SUPPORT OFF CACHE BOOL "" FORCE)
    set(SMTG_RUN_VST_VALIDATOR OFF CACHE BOOL "" FORCE)
    set(SMTG_CREATE_PLUGIN_LINK OFF CACHE BOOL "" FORCE)
    add_subdirectory(${VST3_SDK_ROOT} ${CMAKE_BINARY_DIR}/vst3sdk EXCLUDE_FROM_ALL)
    smtg_enable_vst3_sdk()

    smtg_add_vst3plugin(ku-seu
      src/vst3/include/kuseu/vst3/plugin_ids.hpp
      src/vst3/src/kuseu_processor.hpp
      src/vst3/src/kuseu_processor.cpp
      src/vst3/src/kuseu_controller.hpp
      src/vst3/src/kuseu_controller.cpp
      src/vst3/src/kuseu_view.hpp
      src/vst3/src/kuseu_view.mm
      src/vst3/src/kuseu_factory.cpp
    )
    set_source_files_properties(src/vst3/src/kuseu_view.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    target_include_directories(ku-seu PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src/vst3/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/vst3/src
    )
    target_link_libraries(ku-seu PRIVATE
      sdk
      kuseu_agent
      kuseu_ds
      kuseu_ane
      kuseu_dsp
      "-framework AppKit"
      "-framework Metal"
      "-framework QuartzCore"
    )
    set_target_properties(ku-seu PROPERTIES
      OUTPUT_NAME "${KUSEU_BUNDLE_NAME}"
      OSX_ARCHITECTURES "arm64"
      MACOSX_BUNDLE_BUNDLE_NAME "${KUSEU_BUNDLE_NAME}"
      MACOSX_BUNDLE_GUI_IDENTIFIER "${KUSEU_BUNDLE_ID}"
      MACOSX_BUNDLE_BUNDLE_VERSION "${KUSEU_VERSION_NUMERIC}"
      MACOSX_BUNDLE_SHORT_VERSION_STRING "${KUSEU_VERSION_FULL}"
      MACOSX_BUNDLE_INFO_STRING "${KUSEU_DISPLAY_NAME} ANE Neural Vocal Synthesizer"
    )
    smtg_target_set_bundle(ku-seu
      BUNDLE_IDENTIFIER "${KUSEU_BUNDLE_ID}"
      COMPANY_NAME "ku-seu"
    )

    if(KUSEU_BUILD_TOOLS)
      add_executable(kuseu_ui_preview
        tools/ui_preview/main.mm
        src/vst3/src/kuseu_view.hpp
        src/vst3/src/kuseu_view.mm
      )
      set_source_files_properties(
        tools/ui_preview/main.mm
        src/vst3/src/kuseu_view.mm
        PROPERTIES COMPILE_FLAGS "-fobjc-arc"
      )
      target_include_directories(kuseu_ui_preview PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/vst3/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src/vst3/src
      )
      target_link_libraries(kuseu_ui_preview PRIVATE
        sdk
        kuseu_agent
        kuseu_ds
        kuseu_ane
        kuseu_dsp
        "-framework AppKit"
        "-framework Metal"
        "-framework QuartzCore"
      )
      set_target_properties(kuseu_ui_preview PROPERTIES OSX_ARCHITECTURES "arm64")
    endif()
  endif()
endif()
