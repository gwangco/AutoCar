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
        
        # [UI 개선] 출력 해상도 HD급으로 상향
        self.output_w = 1280
        self.output_h = 720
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

        # --- [UI 개선] 윈도우 분리 ---
        self.win_dashboard = "Driver Dashboard (Main)"  # 영상만 표시
        self.win_settings  = "Settings Panel"           # 트랙바만 표시
        self.win_mask      = "Debug Mask"               # 마스크 확인용

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)

        cv2.namedWindow(self.win_settings, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_settings, 500, 600) # 설정창은 작게

        cv2.namedWindow(self.win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_mask, 400, 250)

        self.init_trackbars()
        
        self.is_processing = False
        self.prev_time = time.time()

    def init_trackbars(self):
        # 트랙바를 모두 'Settings Panel' 창에 생성합니다.
        win = self.win_settings 

        # 1) BEV 변환 설정
        cv2.createTrackbar("Top Width", win, 600, 800, self.nothing)
        cv2.createTrackbar("Btm Width", win, 471, 800, self.nothing)
        cv2.createTrackbar("Top Y",     win, 268, 540, self.nothing)
        cv2.createTrackbar("Btm Y",     win, 539, 540, self.nothing)
        
        # 2) 센서 퓨전 설정
        cv2.createTrackbar("Fusion Scale", win, 500, 1000, self.nothing)
        cv2.createTrackbar("Fusion X", win, 480, 1000, self.nothing)
        cv2.createTrackbar("Fusion Y", win, 500, 1000, self.nothing)
        
        # 3) 지평선 설정
        cv2.createTrackbar("Horizon Cut", win, 0, 400, self.nothing)

        # 4) 차선 인식 (현재 잘 되는 값으로 기본값 설정)
        cv2.createTrackbar("Lane H Min", win, 15, 179, self.nothing)
        cv2.createTrackbar("Lane H Max", win, 45, 179, self.nothing)
        cv2.createTrackbar("Lane S Min", win, 36, 255, self.nothing) 
        cv2.createTrackbar("Lane S Max", win, 255, 255, self.nothing)
        cv2.createTrackbar("Lane V Min", win, 145, 255, self.nothing) 
        cv2.createTrackbar("Lane V Max", win, 255, 255, self.nothing)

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

            # 설정값은 'Settings Panel'에서 가져옵니다.
            win = self.win_settings
            w_top = cv2.getTrackbarPos("Top Width", win)
            w_btm = cv2.getTrackbarPos("Btm Width", win)
            y_top = cv2.getTrackbarPos("Top Y",     win)
            y_btm = cv2.getTrackbarPos("Btm Y",     win)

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
            horizon_y = cv2.getTrackbarPos("Horizon Cut", win)
            if horizon_y > 0:
                # 위쪽을 검은색으로 가림
                cv2.rectangle(final_view, (0, 0), (self.output_w, horizon_y), (0, 0, 0), -1)

            # --- [기능 2] 차선 인식 ---
            final_view_blurred = cv2.GaussianBlur(final_view, (5, 5), 0)
            hsv = cv2.cvtColor(final_view_blurred, cv2.COLOR_BGR2HSV)
            
            h_min = cv2.getTrackbarPos("Lane H Min", win)
            h_max = cv2.getTrackbarPos("Lane H Max", win)
            s_min = cv2.getTrackbarPos("Lane S Min", win)
            s_max = cv2.getTrackbarPos("Lane S Max", win)
            v_min = cv2.getTrackbarPos("Lane V Min", win)
            v_max = cv2.getTrackbarPos("Lane V Max", win)

            lower_yellow = np.array([h_min, s_min, v_min])
            upper_yellow = np.array([h_max, s_max, v_max])
            lane_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
            
            cv2.imshow(self.win_mask, lane_mask)

            # 노이즈 제거
            kernel = np.ones((5, 5), np.uint8)
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 오버레이 레이어 생성 (반투명 효과용)
            overlay = final_view.copy()
            lane_count = 0
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 400:
                    lane_count += 1
                    # 1. 내부 채우기 (형광 초록)
                    cv2.drawContours(overlay, [cnt], -1, (0, 255, 127), -1)
                    
                    x, y, w_box, h_box = cv2.boundingRect(cnt)
                    
                    # 2. 외곽 박스 (Cyan 색상, 조금 더 얇게)
                    cv2.rectangle(final_view, (x, y), (x + w_box, y + h_box), (255, 255, 0), 2)
                    
                    # 3. 중심점
                    M_moments = cv2.moments(cnt)
                    if M_moments["m00"] != 0:
                        cx_blob = int(M_moments["m10"] / M_moments["m00"])
                        cy_blob = int(M_moments["m01"] / M_moments["m00"])
                        # 점을 좀 더 세련되게 (중심은 빨강, 외곽은 흰색 링)
                        cv2.circle(final_view, (cx_blob, cy_blob), 6, (255, 255, 255), -1)
                        cv2.circle(final_view, (cx_blob, cy_blob), 4, (0, 0, 255), -1)

            # 합성 (0.3 투명도)
            cv2.addWeighted(overlay, 0.3, final_view, 0.7, 0, final_view)

            # --- [기능 3] 퓨전: 라이다 점 그리기 ---
            scale = cv2.getTrackbarPos("Fusion Scale", win)
            offset_x = cv2.getTrackbarPos("Fusion X", win) - 500
            offset_y = cv2.getTrackbarPos("Fusion Y", win) - 500
            
            # 해상도가 커졌으므로 센터 좌표 기준도 변경
            lidar_center_x = self.output_w // 2 + offset_x
            lidar_bottom_y = self.output_h + offset_y

            roi_w_px = int(self.ROI_SIDE * scale)
            roi_h_px = int(self.ROI_FRONT * scale)
            
            # ROI 박스 (지평선 아래일 때만)
            if lidar_bottom_y - roi_h_px > horizon_y:
                box_color = (0, 0, 255) if self.detected else (200, 200, 200) # 평소엔 회색
                thickness = 3 if self.detected else 1
                cv2.rectangle(final_view, 
                            (lidar_center_x - roi_w_px, lidar_bottom_y - roi_h_px),
                            (lidar_center_x + roi_w_px, lidar_bottom_y),
                            box_color, thickness)

            # 점 찍기
            for x, y in self.lidar_points:
                u = int(lidar_center_x - (y * scale))
                v = int(lidar_bottom_y - (x * scale))
                if 0 <= u < self.output_w and horizon_y < v < self.output_h:
                    color = (0, 0, 255) if (0 < x < self.ROI_FRONT and abs(y) < self.ROI_SIDE) else (0, 255, 0)
                    cv2.circle(final_view, (u, v), 3, color, -1)

            # --- [UI 개선] 상단 정보 바 (Header Bar) ---
            # 상단 60픽셀 검은색 배경 추가
            header_h = 60
            cv2.rectangle(final_view, (0, 0), (self.output_w, header_h), (20, 20, 20), -1)
            
            # 1. FPS
            fps = 1 / (time.time() - self.prev_time)
            self.prev_time = time.time()
            cv2.putText(final_view, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

            # 2. Lane Count
            lane_color = (0, 255, 0) if lane_count >= 2 else (0, 255, 255) # 2개 이상이면 초록, 아니면 노랑
            cv2.putText(final_view, f"LANE: {lane_count}", (200, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, lane_color, 1)

            # 3. Warning Message (중앙)
            if self.detected:
                warn_text = f"WARNING: OBSTACLE {self.min_dist*100:.0f}cm"
                text_size = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_BOLD, 1.0, 2)[0]
                text_x = (self.output_w - text_size[0]) // 2
                
                # 경고 시 상단 바 빨간색 점멸 효과
                if int(time.time() * 5) % 2 == 0:
                    cv2.rectangle(final_view, (text_x - 20, 5), (text_x + text_size[0] + 20, 55), (0, 0, 255), -1)
                    cv2.putText(final_view, warn_text, (text_x, 42), cv2.FONT_HERSHEY_BOLD, 1.0, (255, 255, 255), 2)
                else:
                    cv2.putText(final_view, warn_text, (text_x, 42), cv2.FONT_HERSHEY_BOLD, 1.0, (0, 0, 255), 2)
            else:
                status = "STATUS: SAFE"
                cv2.putText(final_view, status, (self.output_w // 2 - 100, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

            cv2.imshow(self.win_dashboard, final_view)
            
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