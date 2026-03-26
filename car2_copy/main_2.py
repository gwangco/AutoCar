import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float32  # ← Float32 추가
import numpy as np
import serial        
import struct        


class AutoLaneDriver(Node):
    def __init__(self):
        super().__init__('auto_lane_driver')

        # 1. 설정값 (640x480 해상도 기준)
        self.width = 640
        self.height = 480
        self.center_x = 320  # 화면 중앙 (기준점)

        # 2. 차선 데이터 구독
        self.sub_lane = self.create_subscription(
            Float32MultiArray,
            'lane_detection/data2',
            self.lane_callback,
            10
        )

        # ★ rqt_plot 데이터 모니터링을 위한 퍼블리셔 추가
        self.pub_q1 = self.create_publisher(Float32, 'debug/q1_2', 10)
        self.pub_q2 = self.create_publisher(Float32, 'debug/q2_2', 10)
        self.pub_q3 = self.create_publisher(Float32, 'debug/q3_2', 10)

        # 3. 시리얼 포트 연결 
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
        q1 = (c1 - 290)*3
        q2 = b1 * 5
        q3 = a1 * 0

        # ★ q1, q2, q3 토픽 퍼블리시
        msg_q1 = Float32()
        msg_q1.data = float(q1)
        self.pub_q1.publish(msg_q1)

        msg_q2 = Float32()
        msg_q2.data = float(q2)
        self.pub_q2.publish(msg_q2)

        msg_q3 = Float32()
        msg_q3.data = float(q3)
        self.pub_q3.publish(msg_q3)


        # 조향각 및 속도 계산
        servo_angle = 90 + q1 + q2 + q3
        servo_angle = int(np.clip(servo_angle, 15, 165))

        velocity = 3000

        self.publish_cmd(velocity, servo_angle)

    def publish_cmd(self, v, a):
        packet = struct.pack('<BhB', 0xFE, int(v), int(a))  
        self.ser.write(packet)                              


    def send_stop_signal(self):
        packet = struct.pack('<BhB', 0xFE, 0, 90)  
        self.ser.write(packet)                     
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