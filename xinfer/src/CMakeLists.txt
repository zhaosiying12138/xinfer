cmake_minimum_required(VERSION 3.24)
project(xinfer_host LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Optional cross-platform CPU host helpers shared by CUDA and Ascend deployments.
# Pure CPython + NumPy C extensions; Ascend-specific CANN/DVPP bindings live separately
# under xinfer/platforms/src.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(Threads REQUIRED)

foreach(name _wirefast _preparefast)
  Python_add_library(${name} MODULE WITH_SOABI ${name}.c)
  set_target_properties(${name} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/..")
endforeach()
target_link_libraries(_preparefast PRIVATE Python::NumPy Threads::Threads)
if(UNIX)
  target_link_libraries(_preparefast PRIVATE m)
endif()
