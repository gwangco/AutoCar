import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np

class JetsonGPUCamera(Node):
    def __init__(self):
        super().__init__('jetson_gpu_camera_node1') # 🔥 노드 이름 변경
        self.publisher_ = self.create_publisher(CompressedImage, 'image_raw/compressed1', 10) # 🔥 토픽 이름 변경
        
        # [GPU 가속 최적화 파이프라인]
        # 1. nvarguscamerasrc: 카메라 데이터를 GPU 메모리로 바로 로드
        # 2. nvvidconv: GPU를 사용하여 1280x720 -> 960x540 리사이즈 (CPU 부하 0%)
        # 3. BGRx -> BGR 변환까지 GPU 단에서 처리하여 전송
        pipeline = (
            "nvarguscamerasrc ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, format=NV12, framerate=30/1 ! "
            "nvvidconv flip-method=2 ! video/x-raw, width=960, height=540, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=True"
        )
        
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        self.timer = self.create_timer(0.033, self.timer_callback)
        self.get_logger().info('젯슨: GPU 리사이즈 가속 파이프라인 시작 (960x540) - CAR 1')

    def timer_callback(self):
        ret, frame = self.cap.read()
        if ret:
            # GStreamer에서 이미 리사이즈와 변환이 끝났으므로 
            # 여기서는 추가 작업 없이 바로 압축 전송만 합니다.
            msg = CompressedImage()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.format = "jpeg"
            
            # 압축은 파이썬에서 수행 (가장 안정적인 방식)
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            msg.data = np.array(buffer).tobytes()
            self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = JetsonGPUCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cap.release()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()