# The ROS 2 node: the planner behind topics and a navigation action.
find_package(ament_cmake REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

add_library(wholebody_ros STATIC ros/src/conversions.cpp ros/src/planner_node.cpp ros/src/ros_robot.cpp
  ros/src/spin_thread.cpp ros/src/stop_on_signals.cpp)
target_include_directories(wholebody_ros PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ros/include)
target_link_libraries(wholebody_ros PUBLIC wholebody rclcpp::rclcpp rclcpp_action::rclcpp_action tf2::tf2 tf2_ros::tf2_ros
  ${builtin_interfaces_TARGETS} ${diagnostic_msgs_TARGETS} ${geometry_msgs_TARGETS} ${nav2_msgs_TARGETS}
  ${nav_msgs_TARGETS} ${rcl_interfaces_TARGETS} ${sensor_msgs_TARGETS} ${trajectory_msgs_TARGETS}
  ${visualization_msgs_TARGETS})
add_executable(planner_node ros/src/planner_node_main.cpp)
target_link_libraries(planner_node PRIVATE wholebody_ros)
foreach(target wholebody_ros planner_node)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()
set_target_properties(planner_node PROPERTIES INSTALL_RPATH "$ORIGIN/..")  # the planner's library, in lib/
install(TARGETS planner_node RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(rosgraph_msgs REQUIRED)
  foreach(name conversions ros_robot planner_node)
    # a domain of their own: a robot that runs beside the tests does not hear them
    ament_add_gtest(test_${name} ros/test/test_${name}.cpp TIMEOUT 240 ENV ROS_DOMAIN_ID=87)
    target_link_libraries(test_${name} wholebody_ros ${rosgraph_msgs_TARGETS})
    set_tests_properties(test_${name} PROPERTIES LABELS "ros" RUN_SERIAL ON)
  endforeach()
  # the demo on the test bed, slowed down for a busy machine; skipped unless the workspace with both packages is sourced
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME test_demo COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ros/test/test_demo.py
           v2_open_yard_nav --real-time-factor 0.25)
  set_tests_properties(test_demo PROPERTIES LABELS "ros" RUN_SERIAL ON TIMEOUT 900 SKIP_RETURN_CODE 77
    ENVIRONMENT "ROS_DOMAIN_ID=87")
endif()
ament_package()
