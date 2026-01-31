import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # 1. Rviz2 노드 정의
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        # 만약 저장된 .rviz 설정 파일이 있다면 아래 주석을 해제하여 자동 로드할 수 있습니다.
        arguments=['-d', os.path.join(os.getcwd(), 'lidar_config.rviz')]
    )

    return LaunchDescription([
        rviz_node
    ])