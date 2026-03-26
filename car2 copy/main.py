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
        self.height = 360
        self.center_x = 352  # 화면 중앙 (기준점)


        # --- 제어 게인 ---
        self.kp = 0.25       # 조향 민감도 (P-Gain)
        # ----------------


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
        """차선 데이터 수신 시 호출"""
        # 데이터 유효성 검사
        if len(msg.data) < 3 or (msg.data[0] == 0.0 and msg.data[1] == 0.0 and msg.data[2] == 0.0):
            return


        # 2차 다항식 계수 추출 (x = ay^2 + by + c)
        a, b, c = msg.data


        # 1. 차량 바로 앞(y=360)의 목표 차선 위치 계산
        target_x = a * (self.height**2) + b * self.height + c


        # 2. 오차 계산 (중앙 320에서 얼마나 벗어났는가?)
        error = target_x - self.center_x


        # 3. 조향각(Servo) 계산 (90도 중심)
        servo_angle = 90 + (error * self.kp)
        servo_angle = int(np.clip(servo_angle, 60, 120)) 


        # 4. 속도 고정 (요청하신 대로 100 설정)
        velocity = 3000


        # --- [추가] 터미널 데이터 출력 ---
        log_msg = (f"\n[LANE DATA]\n"
                   f"   Coeffs (a,b,c): {a:.6f}, {b:.4f}, {c:.2f}\n"
                   f"   Target X      : {target_x:.1f} px\n"
                   f"   Error         : {error:.1f} px\n"
                   f"   Final Servo   : {servo_angle} deg")
        self.get_logger().info(log_msg)


        # 5. 명령 전송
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
