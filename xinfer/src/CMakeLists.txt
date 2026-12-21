cmake_minimum_required(VERSION 3.24)
project(xinfer_host LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Optional cross-platform CPU host helpers shared by CUDA and Ascend deployments.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

Python_add_library(_wirefast MODULE WITH_SOABI _wirefast.c)
set_target_properties(_wirefast PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/..")
