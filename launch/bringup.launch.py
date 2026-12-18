import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def generate_launch_description():
    pkg_share = get_package_share_directory('lobby_follower')
    xacro_file = os.path.join(pkg_share, 'description', 'robot.urdf.xacro')
    world_file = os.path.join(pkg_share, 'worlds', 'modern_lobby.sdf')
    bridge_cfg = os.path.join(pkg_share, 'config', 'gz_bridge.yaml')
    slam_cfg = os.path.join(pkg_share, 'config', 'slam_params.yaml')
    nav2_cfg = os.path.join(pkg_share, 'config', 'nav2_params.yaml')

    robot_desc = xacro.process_file(xacro_file).toxml()
    urdf_file = '/tmp/lobby_bot.urdf'
    with open(urdf_file, 'w', encoding='utf-8') as f:
        f.write(robot_desc)

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': ParameterValue(robot_desc, value_type=str),
            'use_sim_time': True
        }]
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_file}'}.items()
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['--ros-args', '-p', f'config_file:={bridge_cfg}'],
        output='screen'
    )

    spawn_robot = TimerAction(period=6.0, actions=[
        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=['-world', 'modern_lobby', '-file', urdf_file, '-name', 'lobby_bot',
                       '-x', '0.0', '-y', '0.0', '-z', '0.05', '-Y', '0.0'],
            output='screen'
        )
    ])

    slam = TimerAction(period=9.0, actions=[
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')
            ),
            launch_arguments={
                'slam_params_file': slam_cfg,
                'use_sim_time': 'true'
            }.items()
        )
    ])

    nav2_nodes = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator']
    nav2 = TimerAction(period=12.0, actions=[
        Node(package='nav2_controller', executable='controller_server',
             name='controller_server', output='screen', parameters=[nav2_cfg]),
        Node(package='nav2_planner', executable='planner_server',
             name='planner_server', output='screen', parameters=[nav2_cfg]),
        Node(package='nav2_behaviors', executable='behavior_server',
             name='behavior_server', output='screen', parameters=[nav2_cfg]),
        Node(package='nav2_bt_navigator', executable='bt_navigator',
             name='bt_navigator', output='screen', parameters=[nav2_cfg]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_navigation', output='screen',
             parameters=[{'use_sim_time': True, 'autostart': True, 'node_names': nav2_nodes}])
    ])

    yolo = TimerAction(period=14.0, actions=[
        Node(package='lobby_follower', executable='yolo_follower.py',
             name='yolo_follower', output='screen',
             parameters=[{'use_sim_time': True}])
    ])

    return LaunchDescription([
        robot_state_publisher,
        gazebo,
        bridge,
        spawn_robot,
        slam,
        nav2,
        yolo
    ])
