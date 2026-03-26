import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Int32MultiArray
import numpy as np
import serial        # ← 추가
import struct        # ← 추가


class AutoLaneDriver(Node):
    def __init__(self):
        super().__init__('auto_lane_driver')


        # 1. 설정값 (640x360 해상도 기준)
        self.width = 640
        self.height = 480
        self.center_x = 290  # 화면 중앙 (기준점)



        # 2. 차선 데이터 구독
        self.sub_lane = self.create_subscription(
            Float32MultiArray,
            'lane_detection/data2',
            self.lane_callback,
            10
        )


        # 3. 시리얼 포트 연결 ← (publisher → serial로 교체)
        self.ser = serial.Serial('/dev/ttyACM0', 115200)


        self.get_logger().info("=== 자율주행 제어 노드 시작 (데이터 모니터링 중) ===")


    def lane_callback(self, msg):
        if len(msg.data) < 6:
            return

        # 근거리 fit1 계수만 사용
        a1, b1, c1 = msg.data[0], msg.data[1], msg.data[2]

        if a1 == 0.0 and b1 == 0.0 and c1 == 0.0:
            return

        # 기존 공식과 동일한 구조
        q2=b1*50
        q1=(c1 - self.center_x) * 5
        servo_angle = 90 + q1 + q2

        servo_angle = int(np.clip(servo_angle, 45, 135))
        print(q)
        velocity = 0
       # print(c1)

        self.publish_cmd(velocity, servo_angle)



    def publish_cmd(self, v, a):
        packet = struct.pack('<BhB', 0xFE, int(v), int(a))  # ← 교체
        self.ser.write(packet)                               # ← 교체


    def send_stop_signal(self):
        packet = struct.pack('<BhB', 0xFE, 0, 90)  # ← 교체
        self.ser.write(packet)                      # ← 교체
        self.get_logger().warn("차량을 즉시 정지합니다.")


def main():
    rclpy.init()
    node = AutoLaneDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.send_stop_signal()
        print("\n사용자에 의해 종료됨")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
