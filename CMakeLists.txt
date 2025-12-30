cmake_minimum_required(VERSION 3.20)

project(KoopmanLab VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Helps VS Code / clangd / cpptools resolve includes.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KOOPMANLAB_BUILD_EXAMPLES "Build examples" ON)
option(KOOPMANLAB_BUILD_TESTS "Build tests" ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(koopmanlab
	src/API.cpp
	src/KoopmanModel.cpp
	src/Solvers.cpp
)

target_include_directories(koopmanlab
	PUBLIC
		$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(koopmanlab PUBLIC Eigen3::Eigen)

if (KOOPMANLAB_BUILD_EXAMPLES)
	add_executable(ex01_classical_edmd examples/ex01_classical_edmd.cpp)
	target_link_libraries(ex01_classical_edmd PRIVATE koopmanlab)

	add_executable(ex02_edmd_dl_mock examples/ex02_edmd_dl_mock.cpp)
	target_link_libraries(ex02_edmd_dl_mock PRIVATE koopmanlab)
endif()

if (KOOPMANLAB_BUILD_TESTS)
	include(FetchContent)
	FetchContent_Declare(
		Catch2
		GIT_REPOSITORY https://github.com/catchorg/Catch2.git
		GIT_TAG v3.5.4
	)
	FetchContent_MakeAvailable(Catch2)

	add_executable(test_dictionaries tests/test_dictionaries.cpp)
	target_link_libraries(test_dictionaries PRIVATE koopmanlab Catch2::Catch2WithMain)

	add_executable(test_linear_recovery tests/test_linear_recovery.cpp)
	target_link_libraries(test_linear_recovery PRIVATE koopmanlab Catch2::Catch2WithMain)
endif()
