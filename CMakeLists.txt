cmake_minimum_required(VERSION 3.8)
project(lobby_follower)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config description launch worlds
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/yolo_follower.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
