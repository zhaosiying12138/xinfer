cmake_minimum_required(VERSION 3.24)
project(xinfer_npu_host LANGUAGES C)

if(NOT UNIX)
  message(FATAL_ERROR "_aclfast requires POSIX dlopen/dlsym for CANN runtime libraries.")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Optional Ascend-only host helper for xinfer.platforms.npu.
# Resolves CANN DVPP V2 and ACL runtime symbols lazily via dlopen at runtime so
# NpuJpegDecoder can issue VDEC and memcpy calls with the Python GIL released.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

Python_add_library(_aclfast MODULE WITH_SOABI _aclfast.c)
target_link_libraries(_aclfast PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(_aclfast PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/..")
