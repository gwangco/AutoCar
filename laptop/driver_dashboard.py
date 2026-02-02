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
        
        # 출력 해상도 (HD)
        self.output_w = 1280
        self.output_h = 720
        self.dst_pts = np.float32([
            [0, 0], [self.output_w, 0],
            [self.output_w, self.output_h], [0, self.output_h]
        ])
        
        # 라이다 데이터 저장소
        self.scan_ranges = []
        self.scan_angles = []
        self.min_dist = 99.0
        self.detected = False

        # 윈도우 설정
        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_settings  = "Settings Panel"
        
        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)

        cv2.namedWindow(self.win_settings, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_settings, 500, 700)

        self.init_trackbars()
        
        self.is_processing = False
        self.prev_time = time.time()

    def init_trackbars(self):
        win = self.win_settings 

        # 1) BEV 변환
        cv2.createTrackbar("Top Width", win, 600, 800, self.nothing)
        cv2.createTrackbar("Btm Width", win, 471, 800, self.nothing)
        cv2.createTrackbar("Top Y",     win, 268, 540, self.nothing)
        cv2.createTrackbar("Btm Y",     win, 539, 540, self.nothing)
        
        # 2) 센서 퓨전 (위치 맞추기)
        cv2.createTrackbar("Fusion Scale", win, 500, 1000, self.nothing)
        cv2.createTrackbar("Fusion X", win, 480, 1000, self.nothing)
        cv2.createTrackbar("Fusion Y", win, 500, 1000, self.nothing)
        
        # 3) 지평선 설정
        cv2.createTrackbar("Horizon Cut", win, 0, 400, self.nothing)

        # 4) [중요] 라이다 감지 영역 (ROI) 및 회전 설정
        cv2.createTrackbar("ROI Front(cm)", win, 80, 200, self.nothing) 
        cv2.createTrackbar("ROI Side(cm)", win, 30, 100, self.nothing)
        cv2.createTrackbar("Lidar Rot 180", win, 1, 1, self.nothing)

        # 5) 차선 인식
        cv2.createTrackbar("Lane H Min", win, 15, 179, self.nothing)
        cv2.createTrackbar("Lane H Max", win, 45, 179, self.nothing)
        cv2.createTrackbar("Lane S Min", win, 36, 255, self.nothing) 
        cv2.createTrackbar("Lane S Max", win, 255, 255, self.nothing)
        cv2.createTrackbar("Lane V Min", win, 145, 255, self.nothing) 
        cv2.createTrackbar("Lane V Max", win, 255, 255, self.nothing)

    def nothing(self, x): pass

    def lidar_callback(self, msg):
        self.scan_ranges = np.array(msg.ranges)
        self.scan_angles = np.linspace(msg.angle_min, msg.angle_max, len(self.scan_ranges))

    def cam_callback(self, data):
        if self.is_processing: return
        self.is_processing = True

        try:
            np_arr = np.frombuffer(data.data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None: return

            h, w = raw.shape[:2]
            cx = w // 2
            win = self.win_settings

            # --- 1. BEV 변환 ---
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

            # --- 2. 차선 인식 ---
            horizon_y = cv2.getTrackbarPos("Horizon Cut", win)
            if horizon_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, horizon_y), (0, 0, 0), -1)

            final_view_blurred = cv2.GaussianBlur(final_view, (5, 5), 0)
            hsv = cv2.cvtColor(final_view_blurred, cv2.COLOR_BGR2HSV)
            
            h_min = cv2.getTrackbarPos("Lane H Min", win)
            h_max = cv2.getTrackbarPos("Lane H Max", win)
            s_min = cv2.getTrackbarPos("Lane S Min", win)
            s_max = cv2.getTrackbarPos("Lane S Max", win)
            v_min = cv2.getTrackbarPos("Lane V Min", win)
            v_max = cv2.getTrackbarPos("Lane V Max", win)

            lower = np.array([h_min, s_min, v_min])
            upper = np.array([h_max, s_max, v_max])
            lane_mask = cv2.inRange(hsv, lower, upper)
            
            kernel = np.ones((5, 5), np.uint8)
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)
            lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            lane_overlay = final_view.copy()
            lane_count = 0
            for cnt in contours:
                if cv2.contourArea(cnt) > 400:
                    lane_count += 1
                    cv2.drawContours(lane_overlay, [cnt], -1, (0, 255, 127), -1)
                    x_box, y_box, w_box, h_box = cv2.boundingRect(cnt)
                    cv2.rectangle(final_view, (x_box, y_box), (x_box+w_box, y_box+h_box), (255, 255, 0), 2)

            cv2.addWeighted(lane_overlay, 0.3, final_view, 0.7, 0, final_view)

            # --- 3. 라이다 처리 및 시각화 ---
            scale = cv2.getTrackbarPos("Fusion Scale", win)
            offset_x = cv2.getTrackbarPos("Fusion X", win) - 500
            offset_y = cv2.getTrackbarPos("Fusion Y", win) - 500
            
            lidar_center_x = self.output_w // 2 + offset_x
            lidar_bottom_y = self.output_h + offset_y

            roi_front_m = cv2.getTrackbarPos("ROI Front(cm)", win) / 100.0
            roi_side_m  = cv2.getTrackbarPos("ROI Side(cm)", win) / 100.0
            is_rot_180  = cv2.getTrackbarPos("Lidar Rot 180", win) == 1

            roi_w_px = int(roi_side_m * scale)
            roi_h_px = int(roi_front_m * scale)
            
            if lidar_bottom_y - roi_h_px > horizon_y:
                box_color = (0, 0, 255) if self.detected else (200, 200, 200)
                thick = 3 if self.detected else 1
                cv2.rectangle(final_view, 
                            (lidar_center_x - roi_w_px, lidar_bottom_y - roi_h_px),
                            (lidar_center_x + roi_w_px, lidar_bottom_y),
                            box_color, thick)

            self.detected = False
            self.min_dist = 99.0

            if len(self.scan_ranges) > 0:
                valid = (self.scan_ranges > 0.05) & (self.scan_ranges < 2.5) & (np.isfinite(self.scan_ranges))
                r = self.scan_ranges[valid]
                theta = self.scan_angles[valid]
                
                rotation_offset = np.pi if is_rot_180 else 0.0
                theta = theta + rotation_offset

                x_pts = r * np.cos(theta)
                y_pts = r * np.sin(theta)

                for i in range(len(x_pts)):
                    x, y = x_pts[i], y_pts[i]
                    u = int(lidar_center_x - (y * scale))
                    v = int(lidar_bottom_y - (x * scale))
                    
                    if 0 <= u < self.output_w and horizon_y < v < self.output_h:
                        if 0 < x < roi_front_m and abs(y) < roi_side_m:
                            self.detected = True
                            if x < self.min_dist: self.min_dist = x
                            cv2.circle(final_view, (u, v), 5, (0, 0, 255), -1)
                        else:
                            cv2.circle(final_view, (u, v), 2, (150, 150, 150), -1)

            # --- 4. 정보 바 (헤더) ---
            header_h = 60
            cv2.rectangle(final_view, (0, 0), (self.output_w, header_h), (20, 20, 20), -1)
            
            fps = 1 / (time.time() - self.prev_time)
            self.prev_time = time.time()
            cv2.putText(final_view, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

            lane_col = (0, 255, 0) if lane_count >= 2 else (0, 255, 255)
            cv2.putText(final_view, f"LANE: {lane_count}", (200, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, lane_col, 1)

            # [수정된 부분] 폰트 상수 오류 수정
            if self.detected:
                warn_text = f"STOP! OBSTACLE {self.min_dist*100:.0f}cm"
                # FONT_HERSHEY_BOLD -> FONT_HERSHEY_SIMPLEX 로 변경 (두께를 2~3으로 주면 굵게 보임)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                thickness = 2
                
                text_size = cv2.getTextSize(warn_text, font, font_scale, thickness)[0]
                text_x = (self.output_w - text_size[0]) // 2
                
                if int(time.time() * 5) % 2 == 0:
                    cv2.rectangle(final_view, (text_x - 20, 5), (text_x + text_size[0] + 20, 55), (0, 0, 255), -1)
                    cv2.putText(final_view, warn_text, (text_x, 42), font, font_scale, (255, 255, 255), thickness)
                else:
                    cv2.putText(final_view, warn_text, (text_x, 42), font, font_scale, (0, 0, 255), thickness)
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