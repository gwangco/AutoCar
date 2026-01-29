import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np

class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher_node')
        self.publisher_ = self.create_publisher(CompressedImage, 'image_raw/compressed', 10)
        
        # CSI 카메라 파이프라인 (1280x720 원본 소스)
        pipeline = (
            "nvarguscamerasrc ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, format=NV12, framerate=30/1 ! "
            "nvvidconv ! video/x-raw, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=True"
        )
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        self.timer = self.create_timer(0.033, self.timer_callback)
        self.get_logger().info('젯슨: 16:9 와이드 영상 송출 중...')

    def timer_callback(self):
        ret, frame = self.cap.read()
        if ret:
            # 해상도를 960x540으로 리사이즈 (성능과 화질의 타협점)
            resized_frame = cv2.resize(frame, (960, 540))
            
            msg = CompressedImage()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.format = "jpeg"
            msg.data = np.array(cv2.imencode('.jpg', resized_frame)[1]).tobytes()
            self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = CameraPublisher()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.cap.release()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()