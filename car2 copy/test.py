import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
import sys
import serial
import struct

class SimpleCommandPublisher(Node):
    def __init__(self):
        super().__init__('simple_command_publisher')
        self.ser = serial.Serial('/dev/ttyACM0', 115200)
        self.get_logger().info("명령 송신 노드 시작됨")

    def send_command(self, velocity, angle):
        packet = struct.pack('<BhB', 0xFE, int(velocity), int(angle))
        self.ser.write(packet)

def main():
    rclpy.init()
    node = SimpleCommandPublisher()

    print("-" * 30)
    print("명령 입력 예시: 1000 90 (속도 1000, 각도 90)")
    print("종료하려면 Ctrl+C")
    print("-" * 30)

    try:
        while rclpy.ok():
            # 터미널에서 사용자 입력을 받음
            user_input = input("속도와 각도를 입력하세요: ").split()
            
            if len(user_input) == 2:
                v, a = map(int, user_input)
                node.send_command(v, a)
            else:
                print("숫자 2개를 띄어쓰기로 입력해주세요!")
                
    except KeyboardInterrupt:
        # 종료 시 정지 명령 전송
        node.send_command(0, 90)
        print("\n프로그램 종료 (차량 정지)")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()