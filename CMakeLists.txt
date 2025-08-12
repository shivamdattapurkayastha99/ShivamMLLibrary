cmake_minimum_required(VERSION 3.10)
project(ml_light VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# library sources
set(MLSRC
    src/Matrix.cpp
    src/CSV.cpp
    src/LinearRegression.cpp
)

add_library(ml_light_lib STATIC ${MLSRC} )
target_include_directories(ml_light_lib PUBLIC ${CMAKE_SOURCE_DIR}/include)

# example executable
add_executable(ml test/main.cpp )
target_link_libraries(ml PRIVATE ml_light_lib)
