import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Int32MultiArray
import numpy as np


class AutoLaneDriver(Node):
    def __init__(self):
        super().__init__('auto_lane_driver')


        # 1. 설정값 (640x360 해상도 기준)
        self.width = 640
        self.height = 360
        self.center_x = 320  # 화면 중앙 (기준점)


        # --- 제어 게인 ---
        self.kp = 0.15        # 조향 민감도 (P-Gain)
        # ----------------


        # 2. 차선 데이터 구독
        self.sub_lane = self.create_subscription(
            Float32MultiArray,
            'lane_detection/data',
            self.lane_callback,
            10
        )


        # 3. 마이크로로스 명령 송신
        self.pub_cmd = self.create_publisher(Int32MultiArray, 'vehicle_cmd1', 10)


        self.get_logger().info("=== 자율주행 제어 노드 시작 (데이터 모니터링 중) ===")


    def lane_callback(self, msg):
        """차선 데이터 수신 시 호출"""
        # 데이터 유효성 검사
        if len(msg.data) < 3 or (msg.data[0] == 0.0 and msg.data[1] == 0.0 and msg.data[2] == 0.0):
            # 차선을 놓쳤을 때의 처리 (현재는 로그만 출력하고 넘어감)
            # self.get_logger().warn("차선을 찾을 수 없습니다.")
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
        velocity = 5000


        # --- [추가] 터미널 데이터 출력 ---
        # 곡률(a), 목표X(Target X), 오차(Error), 출력각도(Servo) 표시
        log_msg = (f"\n[LANE DATA]\n"
                   f"   Coeffs (a,b,c): {a:.6f}, {b:.4f}, {c:.2f}\n"
                   f"   Target X      : {target_x:.1f} px\n"
                   f"   Error         : {error:.1f} px\n"
                   f"   Final Servo   : {servo_angle} deg")
        self.get_logger().info(log_msg)


        # 5. 명령 전송
        self.publish_cmd(velocity, servo_angle)


    def publish_cmd(self, v, a):
        msg = Int32MultiArray()
        msg.data = [int(v), int(a)]
        self.pub_cmd.publish(msg)


    def send_stop_signal(self):
        msg = Int32MultiArray()
        msg.data = [0, 90]
        self.pub_cmd.publish(msg)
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
