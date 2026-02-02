import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np
import time

class DriverDashboardHorizon(Node):
    def __init__(self):
        super().__init__('driver_dashboard_horizon')
        
        # QoS 설정
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.cam_callback, qos_profile)
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, qos_profile)

        cv2.ocl.setUseOpenCL(True)
        
        # 카메라 파라미터
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013*sw, 0.0, 286.071*sw], [0.0, 527.673*sh, 253.892*sh], [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])
        
        # 전체 화면 BEV 설정
        self.output_w = 960
        self.output_h = 540
        self.dst_pts = np.float32([
            [0, 0], [self.output_w, 0],
            [self.output_w, self.output_h], [0, self.output_h]
        ])
        
        # 라이다 설정
        self.ROI_FRONT = 0.50
        self.ROI_SIDE  = 0.20
        self.LIDAR_ROTATION = np.pi 
        self.lidar_points = [] 
        self.min_dist = 99.0
        self.detected = False

        # 윈도우 및 트랙바
        self.win_name = "Sensor Fusion Dashboard"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, 1280, 720)
        
        # 디버깅용 마스크 창
        self.win_mask = "Lane Mask Debug"
        cv2.namedWindow(self.win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_mask, 480, 270)

        self.init_trackbars()
        
        self.is_processing = False
        self.prev_time = time.time()

    def init_trackbars(self):
        # 1) BEV 변환 설정
        cv2.createTrackbar("Top Width", self.win_name, 600, 800, self.nothing)
        cv2.createTrackbar("Btm Width", self.win_name, 471, 800, self.nothing)
        cv2.createTrackbar("Top Y",     self.win_name, 268, 540, self.nothing)
        cv2.createTrackbar("Btm Y",     self.win_name, 539, 540, self.nothing)
        
        # 2) 센서 퓨전 설정
        cv2.createTrackbar("Fusion Scale", self.win_name, 500, 1000, self.nothing)
        cv2.createTrackbar("Fusion X", self.win_name, 480, 1000, self.nothing)
        cv2.createTrackbar("Fusion Y", self.win_name, 500, 1000, self.nothing)
        
        # 3) 지평선 설정
        cv2.createTrackbar("Horizon Cut", self.win_name, 0, 300, self.nothing)

        # 4) 차선 인식 (노란색 HSV) 설정 - 사진 기반 최적값 반영
        cv2.createTrackbar("Lane H Min", self.win_name, 15, 179, self.nothing)
        cv2.createTrackbar("Lane H Max", self.win_name, 45, 179, self.nothing)
        cv2.createTrackbar("Lane S Min", self.win_name, 36, 255, self.nothing) 
        cv2.createTrackbar("Lane S Max", self.win_name, 255, 255, self.nothing)
        cv2.createTrackbar("Lane V Min", self.win_name, 145, 255, self.nothing) 
        cv2.createTrackbar("Lane V Max", self.win_name, 255, 255, self.nothing)

    def nothing(self, x): pass

    def lidar_callback(self, msg):
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        valid = (ranges > 0.05) & (ranges < 2.0) & (np.isfinite(ranges))
        r = ranges[valid]
        theta = angles[valid] + self.LIDAR_ROTATION
        
        x_pts = r * np.cos(theta)
        y_pts = r * np.sin(theta)
        
        self.detected = False
        self.min_dist = 99.0
        
        points = []
        for i in range(len(x_pts)):
            x, y = x_pts[i], y_pts[i]
            points.append((x, y))
            if 0 < x < self.ROI_FRONT and abs(y) < self.ROI_SIDE:
                self.detected = True
                if x < self.min_dist: self.min_dist = x
        self.lidar_points = points

    def cam_callback(self, data):
        if self.is_processing: return
        self.is_processing = True

        try:
            np_arr = np.frombuffer(data.data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None: return

            h, w = raw.shape[:2]
            cx = w // 2

            # BEV 변환
            w_top = cv2.getTrackbarPos("Top Width", self.win_name)
            w_btm = cv2.getTrackbarPos("Btm Width", self.win_name)
            y_top = cv2.getTrackbarPos("Top Y",     self.win_name)
            y_btm = cv2.getTrackbarPos("Btm Y",     self.win_name)

            src_pts = np.float32([
                [cx - w_top, y_top], [cx + w_top, y_top], 
                [cx + w_btm, y_btm], [cx - w_btm, y_btm]
            ])
            M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)

            gpu_frame = cv2.UMat(raw)
            new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
            undist = cv2.undistort(gpu_frame, self.K, self.D, None, new_K)
            bev = cv2.warpPerspective(undist, M, (self.output_w, self.output_h))
            final_view = bev.get()

            # --- [기능 1] 지평선 마스킹 ---
            horizon_y = cv2.getTrackbarPos("Horizon Cut", self.win_name)
            if horizon_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, horizon_y), (0, 0, 0), -1)
                cv2.line(final_view, (0, horizon_y), (self.output_w, horizon_y), (0, 0, 255), 2)

            # --- [기능 2] 차선 인식 및 시각화 강화 ---
            final_view_blurred = cv2.GaussianBlur(final_view, (5, 5), 0)
            hsv = cv2.cvtColor(final_view_blurred, cv2.COLOR_BGR2HSV)
            
            h_min = cv2.getTrackbarPos("Lane H Min", self.win_name)
            h_max = cv2.getTrackbarPos("Lane H Max", self.win_name)
            s_min = cv2.getTrackbarPos("Lane S Min", self.win_name)
            s_max = cv2.getTrackbarPos("Lane S Max", self.win_name)
            v_min = cv2.getTrackbarPos("Lane V Min", self.win_name)
            v_max = cv2.getTrackbarPos("Lane V Max", self.win_name)

            lower_yellow = np.array([h_min, s_min, v_min])
            upper_yellow = np.array([h_max, s_max, v_max])
            lane_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
            
            cv2.imshow(self.win_mask, lane_mask) # 디버그 창 업데이트

            # 노이즈 제거
            kernel = np.ones((5, 5), np.uint8)
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
            
            # 윤곽선 찾기
            contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            lane_overlay = final_view.copy()
            lane_count = 0
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 400: # 너무 작은 노이즈는 패스
                    lane_count += 1
                    
                    # 1. 내부 채우기 (초록색)
                    cv2.drawContours(lane_overlay, [cnt], -1, (0, 255, 0), -1)
                    
                    # 2. 바운딩 박스 그리기 (파란색 네모) - 인식 범위 확인용
                    x, y, w_box, h_box = cv2.boundingRect(cnt)
                    cv2.rectangle(final_view, (x, y), (x + w_box, y + h_box), (255, 0, 0), 2)
                    
                    # 3. 중심점(Centroid) 계산 및 그리기 (빨간 점) - 위치 정확도 확인용
                    M_moments = cv2.moments(cnt)
                    if M_moments["m00"] != 0:
                        cx_blob = int(M_moments["m10"] / M_moments["m00"])
                        cy_blob = int(M_moments["m01"] / M_moments["m00"])
                        cv2.circle(final_view, (cx_blob, cy_blob), 7, (0, 0, 255), -1) # 빨간 큰 점
                        cv2.putText(final_view, "LANE", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # 반투명 합성
            alpha = 0.4
            cv2.addWeighted(lane_overlay, alpha, final_view, 1 - alpha, 0, final_view)

            # --- 상태 텍스트 표시 ---
            status_color = (0, 255, 0) if lane_count > 0 else (0, 0, 255)
            status_text = f"Lanes Detected: {lane_count}"
            cv2.putText(final_view, status_text, (30, 90 + horizon_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)


            # --- [기능 3] 퓨전: 라이다 점 그리기 ---
            scale = cv2.getTrackbarPos("Fusion Scale", self.win_name)
            offset_x = cv2.getTrackbarPos("Fusion X", self.win_name) - 500
            offset_y = cv2.getTrackbarPos("Fusion Y", self.win_name) - 500

            lidar_center_x = self.output_w // 2 + offset_x
            lidar_bottom_y = self.output_h + offset_y

            roi_w_px = int(self.ROI_SIDE * scale)
            roi_h_px = int(self.ROI_FRONT * scale)
            
            if lidar_bottom_y - roi_h_px > horizon_y:
                box_color = (0, 0, 255) if self.detected else (255, 255, 0)
                cv2.rectangle(final_view, 
                            (lidar_center_x - roi_w_px, lidar_bottom_y - roi_h_px),
                            (lidar_center_x + roi_w_px, lidar_bottom_y),
                            box_color, 2)

            for x, y in self.lidar_points:
                u = int(lidar_center_x - (y * scale))
                v = int(lidar_bottom_y - (x * scale))
                
                if 0 <= u < self.output_w and horizon_y < v < self.output_h:
                    if 0 < x < self.ROI_FRONT and abs(y) < self.ROI_SIDE:
                        cv2.circle(final_view, (u, v), 4, (0, 0, 255), -1)
                    else:
                        cv2.circle(final_view, (u, v), 3, (0, 255, 0), -1)

            # STOP 경고
            if self.detected:
                cv2.putText(final_view, f"STOP! {self.min_dist*100:.1f}cm", 
                           (self.output_w//2 - 100, self.output_h//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

            fps = 1 / (time.time() - self.prev_time)
            self.prev_time = time.time()
            cv2.putText(final_view, f"FPS: {fps:.1f}", (30, 50 + horizon_y), 1, 1.2, (255, 255, 255), 2)

            cv2.imshow(self.win_name, final_view)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): rclpy.shutdown()

        finally:
            self.is_processing = False

def main(args=None):
    rclpy.init(args=args)
    node = DriverDashboardHorizon()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()