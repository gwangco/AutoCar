import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float32MultiArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np
import os
from cv_bridge import CvBridge # OpenCV 이미지를 ROS 메시지로 변환

# SSH 접속 시 젯슨 나노 로컬 모니터 출력 설정
os.environ["DISPLAY"] = ":0"

class LaneDetectorBEV(Node):
    def __init__(self):
        super().__init__('lane_detector_bev')
        self.get_logger().info("=== 차선 인식 및 토픽 송신 노드 시작 ===")

        # 1. 설정값 (640x360)
        self.width = 640
        self.height = 360
        self.bridge = CvBridge()

        # BEV 사다리꼴 좌표
        self.src_pts = np.float32([
            [250, 200], [390, 200], [640, 360], [0, 360]
        ])
        self.dst_pts = np.float32([
            [0, 0], [self.width, 0], [self.width, self.height], [0, self.height]
        ])
        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)

        # 차선 인식 파라미터
        self.hsv_white_lower = np.array([0, 0, 180])
        self.hsv_white_upper = np.array([180, 50, 255])
        self.nwindows, self.margin, self.minpix = 10, 50, 50

        # 2. QoS 설정
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 3. 구독 및 발행 설정
        # 카메라 구독
        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed2', self.process_image, qos_profile
        )

        # 결과 영상 발행 (결과 화면을 토픽으로 송신)
        self.pub_lane_img = self.create_publisher(Image, 'lane_detection/output_img2', 10)

        # 차선 데이터 발행 (계수 [L_a, L_b, L_c, R_a, R_b, R_c] 송신)
        self.pub_lane_data = self.create_publisher(Float32MultiArray, 'lane_detection/data2', 10)

    def process_image(self, data):
        # 이미지 디코딩 및 리사이즈
        np_arr = np.frombuffer(data.data, np.uint8)
        img_raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_raw is None: return
        
        img = cv2.resize(img_raw, (self.width, self.height))

        # BEV 변환 및 마스크 생성
        bev_img = cv2.warpPerspective(img, self.M, (self.width, self.height))
        hsv = cv2.cvtColor(bev_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_white_lower, self.hsv_white_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # 슬라이딩 윈도우 인식 (데이터와 결과 이미지 반환)
        left_fit, right_fit, out_img = self.sliding_window_detect(mask, bev_img)

        # --- [토픽 송신 1: 차선 데이터] ---
        lane_data = Float32MultiArray()
        # 데이터가 없을 경우 0으로 채움
        l_coeffs = left_fit if left_fit is not None else [0.0, 0.0, 0.0]
        r_coeffs = right_fit if right_fit is not None else [0.0, 0.0, 0.0]
        lane_data.data = list(l_coeffs) + list(r_coeffs)
        self.pub_lane_data.publish(lane_data)

        # --- [토픽 송신 2: 결과 영상] ---
        if out_img is not None:
            # OpenCV 이미지를 ROS Image 메시지로 변환하여 송신
            img_msg = self.bridge.cv2_to_imgmsg(out_img, encoding="bgr8")
            self.pub_lane_img.publish(img_msg)

        # 모니터 화면 출력 (젯슨 로컬 확인용)
        cv2.imshow("Lane Detection Overlay", out_img)
        cv2.waitKey(1)

    def sliding_window_detect(self, binary_warped, background_img):
        histogram = np.sum(binary_warped[binary_warped.shape[0]//2:, :], axis=0)
        midpoint = int(histogram.shape[0] // 2)
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint

        window_height = int(binary_warped.shape[0] // self.nwindows)
        nonzero = binary_warped.nonzero()
        nonzeroy, nonzerox = np.array(nonzero[0]), np.array(nonzero[1])

        leftx_current, rightx_current = leftx_base, rightx_base
        left_lane_inds, right_lane_inds = [], []
        out_img = background_img.copy()

        for window in range(self.nwindows):
            win_y_low = binary_warped.shape[0] - (window + 1) * window_height
            win_y_high = binary_warped.shape[0] - window * window_height
            win_xleft_low, win_xleft_high = leftx_current - self.margin, leftx_current + self.margin
            win_xright_low, win_xright_high = rightx_current - self.margin, rightx_current + self.margin

            cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
            cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)

            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)

            if len(good_left_inds) > self.minpix: leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > self.minpix: rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)

        left_fit, right_fit = None, None
        try:
            ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])
            if len(left_lane_inds) > 50:
                left_fit = np.polyfit(nonzeroy[left_lane_inds], nonzerox[left_lane_inds], 2)
                left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
                cv2.polylines(out_img, [np.int32(np.vstack([left_fitx, ploty]).T)], False, (0, 255, 255), 3)
            if len(right_lane_inds) > 50:
                right_fit = np.polyfit(nonzeroy[right_lane_inds], nonzerox[right_lane_inds], 2)
                right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
                cv2.polylines(out_img, [np.int32(np.vstack([right_fitx, ploty]).T)], False, (0, 255, 255), 3)
        except: pass

        return left_fit, right_fit, out_img

def main():
    rclpy.init()
    node = LaneDetectorBEV()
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