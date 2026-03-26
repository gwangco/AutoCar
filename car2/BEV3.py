import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np

class DiagnosisLaneDetector(Node):
    def __init__(self):
        super().__init__('diagnosis_lane_detector')
        self.get_logger().info("=== 진단용 노드 시작 (GUI 없음) ===")

        # QoS 설정 (카메라 노드와 맞춰야 함)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, # 만약 안되면 RELIABLE로 바꿔보세요
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 구독 설정 (토픽명 다시 확인 요망)
        self.sub_cam = self.create_subscription(
            CompressedImage, '/image_raw/compressed1', self.process_image, qos_profile
        )
        
        # 발행 설정
        self.pub_lane_data = self.create_publisher(Float32MultiArray, 'lane_detection/data', 10)
        self.pub_compressed_img = self.create_publisher(CompressedImage, 'lane_detection/output_img/compressed', 10)

    def process_image(self, data):
        # [로그 추가] 이 메시지가 터미널에 찍히는지 확인하는 것이 최우선입니다.
        self.get_logger().info("이미지 토픽 수신 성공! 계산 시작...")

        try:
            np_arr = np.frombuffer(data.data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None: 
                self.get_logger().warn("이미지 디코딩 실패")
                return
            
            # --- 연산 부분 (단순화) ---
            # 여기서 슬라이딩 윈도우 등 로직은 동일하게 작동한다고 가정합니다.
            # 테스트를 위해 임시로 [1.0, 2.0, 3.0]을 날려봅니다.
            lane_data = Float32MultiArray()
            lane_data.data = [1.0, 2.0, 3.0] 
            self.pub_lane_data.publish(lane_data)
            self.get_logger().info("차선 데이터 발행 완료!")

        except Exception as e:
            self.get_logger().error(f"에러 발생: {e}")

def main():
    rclpy.init()
    node = DiagnosisLaneDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()