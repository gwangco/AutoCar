import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np
import os

# SSH 접속 시 젯슨 나노 로컬 모니터 출력 설정
os.environ["DISPLAY"] = ":0"

class OptimizedSingleLaneDetector(Node):
    def __init__(self):
        super().__init__('optimized_lane_detector')
        self.get_logger().info("=== 최적화된 단일 차선 인식 노드 시작 ===")

        # 1. 해상도 설정 (640x360)
        self.width = 640
        self.height = 360

        # 2. BEV 사다리꼴 좌표 (src_pts) - 사용자 환경에 맞춰 튜닝 필요
        self.src_pts = np.float32([
            [250, 200], [390, 200], [640, 360], [0, 360]
        ])
        self.dst_pts = np.float32([
            [0, 0], [self.width, 0], [self.width, self.height], [0, self.height]
        ])
        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)

        # 3. 차선 인식 파라미터
        self.hsv_white_lower = np.array([0, 0, 200])
        self.hsv_white_upper = np.array([179, 20, 255])
        self.nwindows, self.margin, self.minpix = 10, 50, 50

        # 4. QoS 설정 (Best Effort 권장)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 5. 구독 및 발행 설정
        # 입력: 카메라 압축 영상
        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed2', self.process_image, qos_profile
        )   
        
        # 출력 1: 결과 영상 (압축하여 재전송 - 프레임 저하 방지 핵심)
        self.pub_compressed_img = self.create_publisher(
            CompressedImage, 'lane_detection/output_img/compressed2', 10
        )
        
        # 출력 2: 차선 데이터 [a, b, c]
        self.pub_lane_data = self.create_publisher(Float32MultiArray, 'lane_detection/data2', 10)

    def process_image(self, data):
        # 이미지 디코딩
        np_arr = np.frombuffer(data.data, np.uint8)
        img_raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_raw is None: return
        
        # 640x360 리사이즈
        img = cv2.resize(img_raw, (self.width, self.height))

        # BEV 변환 및 마스크 생성
        bev_img = cv2.warpPerspective(img, self.M, (self.width, self.height))
        hsv = cv2.cvtColor(bev_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_white_lower, self.hsv_white_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # 단일 차선 인식 (배경 이미지 위에 그리기)
        fit, out_img = self.sliding_window_detect(mask, bev_img)

        # --- [데이터 송신] ---
        lane_data = Float32MultiArray()
        lane_data.data = [float(x) for x in fit] if fit is not None else [0.0, 0.0, 0.0]
        self.pub_lane_data.publish(lane_data)

        # --- [영상 압축 및 재전송] ---
        # JPEG 압축 (퀄리티 80)으로 용량을 줄여 전송 부하 감소
        publish_ok, buffer = cv2.imencode('.jpg', out_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if publish_ok:
            msg = CompressedImage()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.format = "jpeg"
            msg.data = buffer.tobytes()
            self.pub_compressed_img.publish(msg)

        # 젯슨 내부 모니터링 (CPU를 더 아끼려면 이 줄을 주석 처리하세요)
        cv2.imshow("Jetson Single Lane Monitor", out_img)
        cv2.waitKey(1)

    def sliding_window_detect(self, binary_warped, background_img):
        histogram = np.sum(binary_warped[binary_warped.shape[0]//2:, :], axis=0)
        lane_base_x = np.argmax(histogram) # 화면에서 가장 강한 피크 하나 선택

        window_height = int(binary_warped.shape[0] // self.nwindows)
        nonzero = binary_warped.nonzero()
        nonzeroy, nonzerox = np.array(nonzero[0]), np.array(nonzero[1])

        lane_current_x = lane_base_x
        lane_inds = []
        out_img = background_img.copy()

        for window in range(self.nwindows):
            win_y_low = binary_warped.shape[0] - (window + 1) * window_height
            win_y_high = binary_warped.shape[0] - window * window_height
            win_x_low, win_x_high = lane_current_x - self.margin, lane_current_x + self.margin

            cv2.rectangle(out_img, (win_x_low, win_y_low), (win_x_high, win_y_high), (255, 0, 0), 2)

            good_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                         (nonzerox >= win_x_low) & (nonzerox < win_x_high)).nonzero()[0]
            lane_inds.append(good_inds)

            if len(good_inds) > self.minpix:
                lane_current_x = int(np.mean(nonzerox[good_inds]))

        lane_inds = np.concatenate(lane_inds)

        fit = None
        try:
            if len(lane_inds) > 50:
                fit = np.polyfit(nonzeroy[lane_inds], nonzerox[lane_inds], 2)
                ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])
                fitx = fit[0]*ploty**2 + fit[1]*ploty + fit[2]
                pts = np.array([np.transpose(np.vstack([fitx, ploty]))], np.int32)
                cv2.polylines(out_img, pts, False, (0, 255, 255), 3)
        except: pass

        return fit, out_img

def main():
    rclpy.init()
    node = OptimizedSingleLaneDetector()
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