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
        self.get_logger().info("=== 최적화된 단일 차선 인식 노드 (구간 분할 적용) ===")

        # 카메라 해상도 설정 (640x480)
        self.width = 640
        self.height = 480

        self.prev_lane_x = None

        # =========================================================
        # 🌟 [추가] 차선 피팅 구간 분할 (하단 y=0 기준)
        # =========================================================
        # 로봇 바로 앞(0)부터 어디까지를 근거리(Near)로 볼 것인가?
        self.cut1 = 120  # 화면 절반
        # cut1부터 어디까지를 원거리(Far)로 볼 것인가?
        self.cut2 = 220  # 화면 끝까지

        # 왜곡 보정 파라미터
        self.cam_cx = 320.0
        self.cam_cy = 240.0
        self.cam_omega = 0.870
        self.cam_zoom = 1.000

        self.map_x, self.map_y = self._generate_fov_map(
            self.width, self.height, self.cam_cx, self.cam_cy, self.cam_omega, self.cam_zoom
        )
   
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
        self.hsv_white_upper = np.array([200, 50, 255])
        self.nwindows, self.margin, self.minpix = 24, 50, 100

        # QoS 및 토픽 설정
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed2', self.process_image, qos_profile
        )   
        self.pub_compressed_img = self.create_publisher(
            CompressedImage, 'lane_detection/output_img/compressed2', 10
        )
        self.pub_lane_data = self.create_publisher(Float32MultiArray, 'lane_detection/data2', 10)

    def _generate_fov_map(self, w, h, cx, cy, omega, zoom):
        sc = max(w, h) / 2.0
        U, V = np.meshgrid(np.arange(w), np.arange(h))
        X = (U - (w / 2.0)) / (sc * zoom)
        Y = (V - (h / 2.0)) / (sc * zoom)
        R = np.sqrt(X**2 + Y**2)
        Theta = np.arctan2(Y, X)
        
        if omega < 1e-5: return U.astype(np.float32), V.astype(np.float32)
        Rd = (1.0 / omega) * np.arctan(2.0 * R * np.tan(omega / 2.0))
        map_x = (Rd * np.cos(Theta) * sc + cx).astype(np.float32)
        map_y = (Rd * np.sin(Theta) * sc + cy).astype(np.float32)
        return map_x, map_y
  
    def process_image(self, data):
        np_arr = np.frombuffer(data.data, np.uint8)
        img_raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_raw is None: return
        
        img = cv2.remap(img_raw, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        bev_img = cv2.warpPerspective(img, self.M, (self.width, self.height))
        # =========================================================
        # 🌟 추가된 부분: 가우시안 블러 (노이즈 및 바닥 반사 제거)
        # (5, 5)는 뭉개는 정도입니다. 숫자가 클수록(7,7 / 9,9) 더 많이 뭉개집니다.
        bev_img = cv2.GaussianBlur(bev_img, (7, 7), 0)
        # =========================================================

        hsv = cv2.cvtColor(bev_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_white_lower, self.hsv_white_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

       

        # 단일 차선 인식 (2개의 fit 데이터 반환)
        fit1, fit2, out_img = self.sliding_window_detect(mask, bev_img)

        # --- [데이터 송신] ---x
        lane_data = Float32MultiArray()
        out_data = []
        
        # 1. 근거리 데이터 (0 ~ cut1) -> a1, b1, c1
        if fit1 is not None: out_data.extend([float(x) for x in fit1])
        else: out_data.extend([0.0, 0.0, 0.0])
            
        # 2. 원거리 데이터 (cut1 ~ cut2) -> a2, b2, c2
        if fit2 is not None: out_data.extend([float(x) for x in fit2])
        else: out_data.extend([0.0, 0.0, 0.0])

        lane_data.data = out_data
        self.pub_lane_data.publish(lane_data)

        # --- [영상 송신] ---
        publish_ok, buffer = cv2.imencode('.jpg', out_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if publish_ok:
            msg = CompressedImage()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.format = "jpeg"
            msg.data = buffer.tobytes()
            self.pub_compressed_img.publish(msg)

        cv2.waitKey(1)

    def sliding_window_detect(self, binary_warped, background_img):
        flipped_binary = np.flipud(binary_warped)
        histogram = np.sum(flipped_binary[0:flipped_binary.shape[0]//2, :], axis=0)
        
        if self.prev_lane_x is None:
            # [수정] 무작정 가장 센 피크가 아니라, '화면 중앙' 근처에서 찾도록 강제합니다.
            center_x = flipped_binary.shape[1] // 2  # 320
            init_margin = 150  # 중앙 기준 좌우 150픽셀(170~470) 안에서만 탐색
            
            min_init_x = max(0, center_x - init_margin)
            max_init_x = min(len(histogram), center_x + init_margin)
            
            center_hist = histogram[min_init_x:max_init_x]
            
            # 중앙 영역에 유의미한 차선 픽셀이 있다면 거기를 시작점으로!
            if len(center_hist) > 0 and np.max(center_hist) > 50:
                lane_base_x = int(np.argmax(center_hist)) + min_init_x
            else:
                # 중앙에 정 없으면 (완전히 벗어난 상태) 원래대로 전체 탐색
                lane_base_x = int(np.argmax(histogram))

        else:
            search_margin = 30
            min_x = max(0, self.prev_lane_x - search_margin)
            max_x = min(len(histogram), self.prev_lane_x + search_margin)
            roi_histogram = histogram[min_x:max_x]
            
            if len(roi_histogram) > 0 and np.max(roi_histogram) > 50:
                lane_base_x = int(np.argmax(roi_histogram)) + min_x
            else:
                lane_base_x = int(np.argmax(histogram))
                self.prev_lane_x = None

        if np.max(histogram) > 0:
            self.prev_lane_x = lane_base_x

        window_height = int(flipped_binary.shape[0] // self.nwindows)
        nonzero = flipped_binary.nonzero()
        nonzeroy, nonzerox = np.array(nonzero[0]), np.array(nonzero[1])

        lane_current_x = lane_base_x
        lane_inds = []
        out_img = background_img.copy()

        # 🌟 수정: 상단 6개의 박스(가장 노이즈가 심하고 왜곡된 원거리 구역)는 쌓지 않고 버림!
        # 즉, 18개의 박스만 안정적인 중-근거리 구간에 집중적으로 쌓습니다.
        valid_windows = self.nwindows - 10
        
        for window in range(valid_windows):
            win_y_low = window * window_height
            win_y_high = (window + 1) * window_height
            win_x_low = lane_current_x - self.margin
            win_x_high = lane_current_x + self.margin

            orig_y_low = background_img.shape[0] - win_y_high
            orig_y_high = background_img.shape[0] - win_y_low
            cv2.rectangle(out_img, (win_x_low, orig_y_low), (win_x_high, orig_y_high), (255, 0, 0), 2)

            good_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                         (nonzerox >= win_x_low) & (nonzerox < win_x_high)).nonzero()[0]
            lane_inds.append(good_inds)

            if len(good_inds) > self.minpix:
                lane_current_x = int(np.mean(nonzerox[good_inds]))

        lane_inds = np.concatenate(lane_inds)

        # =========================================================
        # 🌟 구간 분할 피팅 로직
        # =========================================================
        y_points = nonzeroy[lane_inds]
        x_points = nonzerox[lane_inds]

        # 1. 인덱스 분리 (y 좌표 기준)
        inds1 = (y_points >= 0) & (y_points < self.cut1)
        inds2 = (y_points >= self.cut1) & (y_points < self.cut2)

        pts_y1, pts_x1 = y_points[inds1], x_points[inds1]
        pts_y2, pts_x2 = y_points[inds2], x_points[inds2]

        fit1 = None
        fit2 = None

        try:
            # 첫 번째 구간 피팅 (초록색 선)
            if len(pts_y1) > 20:  # 최소 픽셀 수 확보 시
                # 🌟 [핵심 해결책] 두꺼운 픽셀 무더기를 Y축(행) 단위로 묶어서 X 좌표의 평균을 냅니다.
                # 수천 개의 노이즈 낀 픽셀이 '1픽셀 두께의 깔끔한 뼈대(Skeleton)'로 압축됩니다.
                unique_y1 = np.unique(pts_y1)
                mean_x1 = np.array([np.mean(pts_x1[pts_y1 == y]) for y in unique_y1])

                # 얇고 선명해진 중심선 데이터로 2차식 피팅! (이제 직진 구간에서 완벽하게 a ≒ 0 을 산출합니다)
                fit1 = np.polyfit(unique_y1, mean_x1, 2)

                
                ploty1 = np.linspace(0, self.cut1 - 1, self.cut1)
                fitx1 = fit1[0]*ploty1**2 + fit1[1]*ploty1 + fit1[2]
                
                draw_ploty1 = flipped_binary.shape[0] - 1 - ploty1
                pts1 = np.array([np.transpose(np.vstack([fitx1, draw_ploty1]))], np.int32)
                cv2.polylines(out_img, pts1, False, (0, 255, 0), 3) # 초록색
                # 🌟 [핵심] 하단(y=0)일수록 가중치를 높게 (예: 10배), 상단일수록 낮게(1배) 줍니다.
                # # pts_y1은 0(하단) ~ self.cut1(상단) 값을 가집니다.
                # weights = 1.0 + 9.0 * ((self.cut1 - pts_y1) / self.cut1)
                
                # # w=weights 파라미터를 추가하여 가중치 피팅 실행!
                # fit1 = np.polyfit(pts_y1, pts_x1, 2, w=weights)
                
                # ploty1 = np.linspace(0, self.cut1 - 1, self.cut1)
                # fitx1 = fit1[0]*ploty1**2 + fit1[1]*ploty1 + fit1[2]
                
                # draw_ploty1 = flipped_binary.shape[0] - 1 - ploty1
                # pts1 = np.array([np.transpose(np.vstack([fitx1, draw_ploty1]))], np.int32)
                # cv2.polylines(out_img, pts1, False, (0, 255, 0), 3) # 초록색
                # # fit1 = np.polyfit(pts_y1, pts_x1, 2)
                # # ploty1 = np.linspace(0, self.cut1 - 1, self.cut1)
                # # fitx1 = fit1[0]*ploty1**2 + fit1[1]*ploty1 + fit1[2]
                
                # # draw_ploty1 = flipped_binary.shape[0] - 1 - ploty1
                # # pts1 = np.array([np.transpose(np.vstack([fitx1, draw_ploty1]))], np.int32)
                # # cv2.polylines(out_img, pts1, False, (0, 255, 0), 3) # 초록색

            # 두 번째 구간 피팅 (노란색 선)
            if len(pts_y2) > 20:
                fit2 = np.polyfit(pts_y2, pts_x2, 2)
                ploty2 = np.linspace(self.cut1, self.cut2 - 1, self.cut2 - self.cut1)
                fitx2 = fit2[0]*ploty2**2 + fit2[1]*ploty2 + fit2[2]
                
                draw_ploty2 = flipped_binary.shape[0] - 1 - ploty2
                pts2 = np.array([np.transpose(np.vstack([fitx2, draw_ploty2]))], np.int32)
                cv2.polylines(out_img, pts2, False, (0, 255, 255), 3) # 노란색
        except: pass

        return fit1, fit2, out_img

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