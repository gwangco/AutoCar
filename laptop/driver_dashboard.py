import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
import cv2
import numpy as np
import time
import threading

class DriverDashboardHorizon(Node):
    def __init__(self):
        super().__init__('driver_dashboard_horizon')

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.cb_group = ReentrantCallbackGroup()
        self.data_lock = threading.Lock()
        self.is_running = True

        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.cam_callback, qos_profile, callback_group=self.cb_group)
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, qos_profile, callback_group=self.cb_group)

        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(True)

        self.base_w, self.base_h = 640, 480
        
        self.map_x = None
        self.map_y = None
        self.prev_fov_params = None

        self.output_w = 1280
        self.output_h = 720
        self.dst_pts = np.float32([[0, 0], [self.output_w, 0], [self.output_w, self.output_h], [0, self.output_h]])

        self.latest_compressed_data = None
        self.new_frame_available = False
        
        self.scan_ranges = np.array([])
        self.scan_angles = np.array([])
        self.prev_bev_params = None
        self.M = None

        self.warning_level = 0
        self.min_dist = 99.0
        self.fps = 0
        self.prev_time = time.time()

        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_original  = "Original View (BEV Guide)"
        self.win_settings  = "Settings Panel"

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)
        
        cv2.namedWindow(self.win_original, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_original, 640, 480)
        
        cv2.namedWindow(self.win_settings, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_settings, 500, 1000)

        # [추가됨] 마우스 클릭 좌표를 저장할 변수
        self.clicked_point = None
        # [추가됨] 대시보드 윈도우에 마우스 콜백 함수 연결
        cv2.setMouseCallback(self.win_dashboard, self.mouse_callback_event)

        self.init_trackbars()
        self.ui_params = {}

    # [추가됨] 마우스 클릭 이벤트 처리 함수
    def mouse_callback_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)
            self.get_logger().info(f"Screen clicked at X:{x}, Y:{y}")

    def init_trackbars(self):
        win = self.win_settings
        cv2.createTrackbar("Use Lidar", win, 0, 1, lambda x: None) 
        cv2.createTrackbar("Use Undistort", win, 1, 1, lambda x: None) 
        cv2.createTrackbar("Cam Center X", win, 479, 640, lambda x: None)
        cv2.createTrackbar("Cam Center Y", win, 269, 480, lambda x: None)
        cv2.createTrackbar("FOV Omega", win, 870, 2000, lambda x: None) 
        cv2.createTrackbar("FOV Zoom", win, 727, 2000, lambda x: None)  
        
        cv2.createTrackbar("Center X Offset", win, 500, 1000, lambda x: None)
        cv2.createTrackbar("View Top W", win, 200, 800, lambda x: None)
        cv2.createTrackbar("View Btm W", win, 500, 800, lambda x: None)
        cv2.createTrackbar("View Top Y", win, 300, 540, lambda x: None)
        cv2.createTrackbar("View Btm Y", win, 540, 540, lambda x: None)
        
        cv2.createTrackbar("Lidar Zoom", win, 500, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move X", win, 480, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move Y", win, 500, 1000, lambda x: None)
        
        cv2.createTrackbar("Cut Sky", win, 0, 500, lambda x: None) 
        cv2.createTrackbar("Warn Dist", win, 80, 200, lambda x: None)
        cv2.createTrackbar("Warn Width", win, 30, 100, lambda x: None)
        cv2.createTrackbar("Lidar Flip", win, 1, 1, lambda x: None)
        
        cv2.createTrackbar("Lane Color Min", win, 15, 179, lambda x: None)
        cv2.createTrackbar("Lane Color Max", win, 45, 179, lambda x: None)
        cv2.createTrackbar("Lane Vivid Min", win, 36, 255, lambda x: None)
        cv2.createTrackbar("Lane Vivid Max", win, 255, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Min", win, 145, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Max", win, 255, 255, lambda x: None)
        cv2.createTrackbar("Lane Width PX", win, 650, 1200, lambda x: None)

    def fetch_all_trackbars(self):
        win = self.win_settings
        try:
            self.ui_params = {
                "use_lidar": cv2.getTrackbarPos("Use Lidar", win) == 1,
                "use_undistort": cv2.getTrackbarPos("Use Undistort", win) == 1,
                "cx_cam": cv2.getTrackbarPos("Cam Center X", win),
                "cy_cam": cv2.getTrackbarPos("Cam Center Y", win),
                "omega": cv2.getTrackbarPos("FOV Omega", win) / 1000.0 + 1e-5,
                "zoom": cv2.getTrackbarPos("FOV Zoom", win) / 1000.0 + 0.01,
                "cx_offset": cv2.getTrackbarPos("Center X Offset", win) - 500,
                "w_top": cv2.getTrackbarPos("View Top W", win),
                "w_btm": cv2.getTrackbarPos("View Btm W", win),
                "y_top": cv2.getTrackbarPos("View Top Y", win),
                "y_btm": cv2.getTrackbarPos("View Btm Y", win),
                "lidar_zoom": cv2.getTrackbarPos("Lidar Zoom", win),
                "lidar_x": cv2.getTrackbarPos("Lidar Move X", win) - 500,
                "lidar_y": cv2.getTrackbarPos("Lidar Move Y", win) - 500,
                "cut_sky": cv2.getTrackbarPos("Cut Sky", win),
                "warn_dist": cv2.getTrackbarPos("Warn Dist", win) / 100.0,
                "warn_width": cv2.getTrackbarPos("Warn Width", win) / 100.0,
                "lidar_flip": cv2.getTrackbarPos("Lidar Flip", win) == 1,
                "hsv_lower": np.array([cv2.getTrackbarPos("Lane Color Min", win),
                                       cv2.getTrackbarPos("Lane Vivid Min", win),
                                       cv2.getTrackbarPos("Lane Light Min", win)]),
                "hsv_upper": np.array([cv2.getTrackbarPos("Lane Color Max", win),
                                       cv2.getTrackbarPos("Lane Vivid Max", win),
                                       cv2.getTrackbarPos("Lane Light Max", win)]),
                "lane_width": cv2.getTrackbarPos("Lane Width PX", win)
            }
        except cv2.error:
            pass

    def robust_polyfit(self, y_data, x_data):
        if len(y_data) < 5: return None
        y_arr, x_arr = np.array(y_data), np.array(x_data)
        try:
            p_init = np.polyfit(y_arr, x_arr, 2)
            x_pred = np.polyval(p_init, y_arr)
            err = np.abs(x_arr - x_pred)
            threshold = np.percentile(err, 80)
            inliers = err <= threshold
            if np.sum(inliers) >= 5:
                return np.polyfit(y_arr[inliers], x_arr[inliers], 2)
            return p_init
        except (np.linalg.LinAlgError, TypeError):
            return None

    def compute_center_poly(self, left_poly, right_poly, y_start, y_end, half_width):
        if left_poly is None and right_poly is None: return None
        y_eval = np.linspace(y_start, y_end, 20)
        if left_poly is not None and right_poly is not None:
            x_center = (np.polyval(left_poly, y_eval) + np.polyval(right_poly, y_eval)) / 2.0
        elif left_poly is not None:
            x_center = np.polyval(left_poly, y_eval) + half_width
        else:
            x_center = np.polyval(right_poly, y_eval) - half_width
        try: return np.polyfit(y_eval, x_center, 2)
        except np.linalg.LinAlgError: return None

    def generate_fov_map(self, w, h, cx, cy, omega, zoom):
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

    def cam_callback(self, data):
        if not self.is_running: return
        with self.data_lock:
            self.latest_compressed_data = data.data
            self.new_frame_available = True

    def lidar_callback(self, msg):
        if not self.is_running: return
        if self.ui_params and not self.ui_params.get("use_lidar", False): return
        with self.data_lock:
            self.scan_ranges = np.array(msg.ranges)
            self.scan_angles = np.linspace(msg.angle_min, msg.angle_max, len(self.scan_ranges))

    def run_gui_loop(self):
        while self.is_running and rclpy.ok():
            compressed_data, scan_ranges, scan_angles = None, None, None

            with self.data_lock:
                if self.new_frame_available:
                    compressed_data = self.latest_compressed_data
                    if self.ui_params.get("use_lidar", False):
                        scan_ranges = self.scan_ranges.copy()
                        scan_angles = self.scan_angles.copy()
                    self.new_frame_available = False
            
            if compressed_data is None:
                cv2.waitKey(1) 
                continue

            np_arr = np.frombuffer(compressed_data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None: continue

            h, w = raw.shape[:2]
            
            self.fetch_all_trackbars()
            if not self.ui_params: continue
            up = self.ui_params 

            fov_params = (w, h, up["cx_cam"], up["cy_cam"], up["omega"], up["zoom"])

            if up["use_undistort"]:
                if self.prev_fov_params != fov_params:
                    self.map_x, self.map_y = self.generate_fov_map(*fov_params)
                    self.prev_fov_params = fov_params
                processed_raw = cv2.remap(raw, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            else:
                processed_raw = raw

            cx_bev = w // 2 
            proc_h, proc_w = processed_raw.shape[:2]
            shifted_cx = cx_bev + up["cx_offset"]

            bev_params = (up["w_top"], up["w_btm"], up["y_top"], up["y_btm"], shifted_cx)
            src_pts = np.float32([
                [shifted_cx - up["w_top"], up["y_top"]],
                [shifted_cx + up["w_top"], up["y_top"]],
                [shifted_cx + up["w_btm"], up["y_btm"]],
                [shifted_cx - up["w_btm"], up["y_btm"]]
            ])
            src_pts[:, 0] = np.clip(src_pts[:, 0], 0, proc_w - 1)
            src_pts[:, 1] = np.clip(src_pts[:, 1], 0, proc_h - 1)

            if bev_params != self.prev_bev_params:
                self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
                self.prev_bev_params = bev_params

            final_view = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))

            # --- [추가됨] 마우스 클릭 자동 색상 캘리브레이션 로직 ---
            # 오버레이(글씨, 박스 등)가 그려지기 전의 순수 이미지를 기준으로 색상을 추출합니다.
            if self.clicked_point is not None:
                cx, cy = self.clicked_point
                self.clicked_point = None # 초기화
                
                if 0 <= cx < self.output_w and 0 <= cy < self.output_h:
                    # 클릭한 픽셀의 BGR 값을 가져와 HSV로 변환
                    pixel_bgr = final_view[cy, cx]
                    pixel_hsv = cv2.cvtColor(np.uint8([[pixel_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
                    p_h, p_s, p_v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                    
                    # 주변 색상을 충분히 포함할 수 있도록 마진(오차 여유분) 설정
                    margin_h = 15 # 색상(Hue) 마진
                    margin_s = 50 # 채도(Saturation) 마진
                    margin_v = 50 # 명도(Value) 마진
                    
                    # 트랙바 값을 클릭한 색상 기준으로 자동 셋팅
                    win = self.win_settings
                    cv2.setTrackbarPos("Lane Color Min", win, max(0, p_h - margin_h))
                    cv2.setTrackbarPos("Lane Color Max", win, min(179, p_h + margin_h))
                    cv2.setTrackbarPos("Lane Vivid Min", win, max(0, p_s - margin_s))
                    cv2.setTrackbarPos("Lane Vivid Max", win, min(255, p_s + margin_s))
                    cv2.setTrackbarPos("Lane Light Min", win, max(0, p_v - margin_v))
                    cv2.setTrackbarPos("Lane Light Max", win, min(255, p_v + margin_v))
                    
                    self.get_logger().info(f"Auto Calibrated! Base HSV: [{p_h}, {p_s}, {p_v}]")

            # 이하 차선 그리기 및 분할 피팅 (이전과 동일)
            horizon_y = max(0, min(up["cut_sky"], self.output_h - 10))
            if horizon_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, horizon_y), (0, 0, 0), -1)

            roi_view = final_view[horizon_y:, :] 
            hsv = cv2.cvtColor(roi_view, cv2.COLOR_BGR2HSV)
            
            # 여기서 up["hsv_lower/upper"]는 바로 위에서 트랙바를 통해 업데이트된 값을 즉시 반영합니다.
            mask_roi = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])
            
            contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            left_pts_x, left_pts_y, right_pts_x, right_pts_y = [], [], [], []
            mid_x = self.output_w // 2
            split_y = horizon_y + int((self.output_h - horizon_y) * 0.5)
            
            cv2.line(final_view, (0, split_y), (self.output_w, split_y), (50, 50, 150), 1) 
            cv2.line(final_view, (mid_x, horizon_y), (mid_x, self.output_h), (100, 100, 100), 1) 

            for cnt in contours:
                if cv2.contourArea(cnt) > 150:
                    cnt[:, 0, 1] += horizon_y 
                    x_box, y_box, w_box, h_box = cv2.boundingRect(cnt)
                    cx_box = x_box + w_box // 2
                    
                    cv2.drawContours(final_view, [cnt], -1, (0, 200, 100), 2)

                    pts = cnt.reshape(-1, 2)[::10] 
                    if cx_box < mid_x:
                        left_pts_x.extend(pts[:, 0]); left_pts_y.extend(pts[:, 1])
                    else:
                        right_pts_x.extend(pts[:, 0]); right_pts_y.extend(pts[:, 1])

            half_width = (up["lane_width"] if up["lane_width"] > 0 else 600) // 2
            
            l_arr_x, l_arr_y = np.array(left_pts_x), np.array(left_pts_y)
            r_arr_x, r_arr_y = np.array(right_pts_x), np.array(right_pts_y)

            l_near_mask = l_arr_y >= split_y
            l_near_x, l_near_y = l_arr_x[l_near_mask], l_arr_y[l_near_mask]
            l_far_x, l_far_y = l_arr_x[~l_near_mask], l_arr_y[~l_near_mask]

            r_near_mask = r_arr_y >= split_y
            r_near_x, r_near_y = r_arr_x[r_near_mask], r_arr_y[r_near_mask]
            r_far_x, r_far_y = r_arr_x[~r_near_mask], r_arr_y[~r_near_mask]

            l_near_poly = self.robust_polyfit(l_near_y, l_near_x) if len(l_near_x) > 0 else None
            r_near_poly = self.robust_polyfit(r_near_y, r_near_x) if len(r_near_x) > 0 else None
            center_near_poly = self.compute_center_poly(l_near_poly, r_near_poly, split_y, self.output_h, half_width)

            l_far_poly = self.robust_polyfit(l_far_y, l_far_x) if len(l_far_x) > 0 else None
            r_far_poly = self.robust_polyfit(r_far_y, r_far_x) if len(r_far_x) > 0 else None
            center_far_poly = self.compute_center_poly(l_far_poly, r_far_poly, horizon_y, split_y, half_width)

            ui_x, ui_y, ui_box_w, ui_box_h = self.output_w - 380, 80, 360, 130
            cv2.rectangle(final_view, (ui_x, ui_y), (ui_x + ui_box_w, ui_y + ui_box_h), (30, 30, 30), -1)
            cv2.rectangle(final_view, (ui_x, ui_y), (ui_x + ui_box_w, ui_y + ui_box_h), (150, 150, 150), 2)

            if center_near_poly is not None:
                plot_y_near = np.linspace(split_y, self.output_h, 25)
                plot_x_near = np.polyval(center_near_poly, plot_y_near)
                pts_near = np.vstack((plot_x_near, plot_y_near)).astype(np.int32).T
                cv2.polylines(final_view, [pts_near], False, (0, 165, 255), 6)

            if center_far_poly is not None:
                plot_y_far = np.linspace(max(horizon_y, 0), split_y, 25)
                plot_x_far = np.polyval(center_far_poly, plot_y_far)
                pts_far = np.vstack((plot_x_far, plot_y_far)).astype(np.int32).T
                cv2.polylines(final_view, [pts_far], False, (255, 100, 0), 6)
            
            if center_near_poly is not None:
                a, b, c_val = center_near_poly
                cv2.putText(final_view, f"Near Crv(a): {a:.5f}", (ui_x + 15, ui_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(final_view, f"Near Ang(b): {b:.3f}", (ui_x + 15, ui_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(final_view, f"Offset(c): {c_val - mid_x:.1f} px", (ui_x + 15, ui_y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(final_view, "Near Fit Failed", (ui_x + 70, ui_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            self.warning_level = 0
            if up["use_lidar"]:
                lidar_center_x = self.output_w//2 + up["lidar_x"]
                lidar_bottom_y = self.output_h + up["lidar_y"]
                roi_w_px = int(up["warn_width"] * up["lidar_zoom"])
                roi_h_px = int(up["warn_dist"] * up["lidar_zoom"])

                if scan_ranges is not None and len(scan_ranges) > 0:
                    valid = (scan_ranges > 0.05) & (scan_ranges < 5.0) & np.isfinite(scan_ranges)
                    if np.any(valid): 
                        r = scan_ranges[valid]
                        theta = scan_angles[valid] + (np.pi if up["lidar_flip"] else 0)
                        x, y = r*np.cos(theta), r*np.sin(theta)
                        u = (lidar_center_x - (y * up["lidar_zoom"])).astype(np.int32)
                        v = (lidar_bottom_y - (x * up["lidar_zoom"])).astype(np.int32)
                        
                        screen = (u>=0) & (u<self.output_w) & (v>horizon_y) & (v<self.output_h)
                        x_f, y_f, u_f, v_f = x[screen], y[screen], u[screen], v[screen]
                        
                        if len(x_f) > 0:
                            roi_mask = (x_f > 0) & (x_f < up["warn_dist"]) & (np.abs(y_f) < up["warn_width"])
                            safe_u, safe_v = u_f[~roi_mask], v_f[~roi_mask]
                            final_view[safe_v, safe_u] = (150, 150, 150)
                            final_view[safe_v, np.clip(safe_u+1, 0, self.output_w-1)] = (150, 150, 150)
                            final_view[np.clip(safe_v+1, 0, self.output_h-1), safe_u] = (150, 150, 150)

                            if np.sum(roi_mask) > 5:
                                self.min_dist = np.min(x_f[roi_mask])
                                if self.min_dist < 0.5: self.warning_level = 2
                                elif self.min_dist < 0.8: self.warning_level = 1
                                for uu, vv in zip(u_f[roi_mask], v_f[roi_mask]):
                                    cv2.circle(final_view, (uu, vv), 5, (0, 0, 255), -1)

                box_color = (0, 0, 255) if self.warning_level==2 else (0, 165, 255) if self.warning_level==1 else (200, 200, 200)
                cv2.rectangle(final_view, (lidar_center_x-roi_w_px, lidar_bottom_y-roi_h_px),
                                          (lidar_center_x+roi_w_px, lidar_bottom_y), box_color, 3 if self.warning_level else 1)

            cv2.rectangle(final_view, (0, 0), (self.output_w, 60), (20, 20, 20), -1)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1/dt if dt>0 else 0)

            cv2.putText(final_view, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)
            cv2.putText(final_view, f"L_Pts:{len(left_pts_x)} R_Pts:{len(right_pts_x)}", (200, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 1)
            
            status_text = "STATUS: SAFE" if self.warning_level == 0 else f"WARN {self.min_dist*100:.0f}cm"
            color = (255, 255, 255) if self.warning_level == 0 else (0, 165, 255) if self.warning_level == 1 else (0, 0, 255)
            if up["use_lidar"]:
                cv2.putText(final_view, status_text, (self.output_w//2-120, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2 if self.warning_level else 1)
            else:
                cv2.putText(final_view, "LIDAR OFF (CAM MODE)", (self.output_w//2-150, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (150, 150, 150), 1)

            # [추가됨] 마우스 픽업 안내 텍스트 표시
            cv2.putText(final_view, "Click lane to auto-pick color", (self.output_w - 380, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1)

            original_display = processed_raw.copy()
            src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
            cv2.polylines(original_display, [src_pts_int], True, (0, 255, 0), 2)
            cv2.imshow(self.win_original, original_display)
            cv2.imshow(self.win_dashboard, final_view)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.is_running = False
                break

def main(args=None):
    rclpy.init(args=args)
    node = DriverDashboardHorizon()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()
    
    try: node.run_gui_loop()
    except KeyboardInterrupt: pass
    finally:
        node.is_running = False
        cv2.destroyAllWindows()
        if rclpy.ok():
            executor.shutdown()
            node.destroy_node()
            try: rclpy.shutdown()
            except Exception: pass
        ros_thread.join(timeout=1.0)

if __name__=='__main__':
    main()