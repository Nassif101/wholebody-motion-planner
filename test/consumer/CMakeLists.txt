# Uses an installed wholebody_motion_planner: cmake -S test/consumer -B build -DCMAKE_PREFIX_PATH=<prefix>
cmake_minimum_required(VERSION 3.24)
project(wholebody_consumer LANGUAGES CXX)
find_package(wholebody_motion_planner CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE wholebody::wholebody)
