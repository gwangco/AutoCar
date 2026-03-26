import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np

class RemoteLaneViewer(Node):
    def __init__(self):
        super().__init__('remote_lane_viewer')
        self.get_logger().info("=== 원격 차선 모니터링 프로그램 시작 ===")

        #1. QoS 설정 (보내는 쪽의 BEST_EFFORT 설정과 반드시 일치해야 함)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 2. 압축 이미지 구독 (토픽명: lane_detection/output_img/compressed)
        self.subscription = self.create_subscription(
            CompressedImage,
            'lane_detection/output_img/compressed2',
            self.listener_callback,
            qos_profile
        )

    def listener_callback(self, data):
        """압축된 JPEG 데이터를 받아 디코딩 후 화면에 표시"""
        try:
            # 1. 압축된 바이트 데이터를 numpy 배열로 변환
            np_arr = np.frombuffer(data.data, np.uint8)

            # 2. JPEG 포맷을 OpenCV 이미지(BGR)로 디코딩 (압축 해제)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if cv_image is not None:
                # 3. 화면에 출력
                cv2.imshow("Remote Lane Detection Monitor", cv_image)
                
                # 'q' 키를 누르면 종료
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.get_logger().info("종료 중...")
                    rclpy.shutdown()
            else:
                self.get_logger().warn("이미지 디코딩 실패")

        except Exception as e:
            self.get_logger().error(f"에러 발생: {e}")

def main(args=None):
    rclpy.init(args=args)
    
    node = RemoteLaneViewer()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()