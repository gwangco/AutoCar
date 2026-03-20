import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, LaserScan
from std_msgs.msg import Int32MultiArray          # ← 아두이노 제어용 추가
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

import cv2
import numpy as np
import time
import threading
import warnings

# ==================== KALMAN FILTER ====================
class SimpleKalmanFilter:
    def __init__(self, Q=0.01, R=0.1, initial_value=0.0):
        self.Q = Q
        self.R = R
        self.x = initial_value
        self.P = 1.0
        self.first = True

    def update(self, measurement):
        if self.first:
            self.x = measurement
            self.P = 1.0
            self.first = False
            return self.x
        P_pred = self.P + self.Q
        K = P_pred / (P_pred + self.R)
        self.x = self.x + K * (measurement - self.x)
        self.P = (1 - K) * P_pred
        return self.x

class DriverDashboardHorizon(Node):
    def __init__(self):
        super().__init__('driver_dashboard_horizon')

        # ────────────── 실제 경기 규정 치수 (mm 단위) ──────────────
        self.REAL_LANE_WIDTH_MM    = 450.0          
        self.REAL_BOUNDARY_WIDTH   = 50.0           
        self.REAL_TOTAL_WIDTH_MM   = 1350.0         
        self.BEV_WIDTH_PX          = 1280           
        self.BEV_HEIGHT_PX         = 720            

        self.PX_PER_MM = self.BEV_WIDTH_PX / self.REAL_TOTAL_WIDTH_MM
        self.MM_PER_PX = 1.0 / self.PX_PER_MM

        print(f"[INFO] BEV scale: {self.PX_PER_MM:.4f} px/mm, {self.MM_PER_PX:.4f} mm/px")

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.cb_group = ReentrantCallbackGroup()
        self.data_lock = threading.Lock()
        self.is_running = True

        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.cam_callback,
            qos_profile, callback_group=self.cb_group
        )
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback,
            qos_profile, callback_group=self.cb_group
        )

        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(True)

        # KALMAN FILTER
        self.kf_steer = SimpleKalmanFilter(Q=1.0, R=4.0)
        self.kf_center_x = SimpleKalmanFilter(Q=20, R=100)
        self.kf_curve = SimpleKalmanFilter(Q=0.0006, R=0.003)

        self.map_x = None
        self.map_y = None
        self.prev_fov_params = None

        self.output_w = 1280
        self.output_h = 720
        self.dst_pts = np.float32([[0, 0], [self.output_w, 0], [self.output_w, self.output_h], [0, self.output_h]])

        self.latest_compressed_data = None
        self.new_frame_available = False

        self.M = np.eye(3, dtype=np.float32)
        self.Minv = np.eye(3, dtype=np.float32)
        self.prev_bev_params = None

        self.fps = 0.0
        self.prev_time = time.time()

        self.best_center_near = None
        self.best_center_far = None
        self.alpha = 0.60
        self.learned_lane_width_mm = None          
        self.filtered_curve = 0.0
        self.filtered_steer_angle = 0.0

        self.miss_center_near = 0
        self.miss_center_far = 0
        self.center_miss_limit = 4
        self.prev_status_near = "NONE"
        self.prev_status_far = "NONE"

        self.gate_da = 0.015
        self.gate_db = 4.0
        self.gate_dc = 200.0
        self.inlier_residual_px = 22.0

        self.cc_min_area = 20
        self.cc_min_h = 5
        self.cc_max_w = 800
        self.cc_max_aspect = 15.0
        self.cc_keep_top_per_side = 12

        # LiDAR 회피 상태 관리 변수
        self.latest_scan = None
        self.lidar_detected = False
        self.lidar_min_distance = 99.0
        self.obstacle_side = "NONE"  # LEFT, RIGHT, CENTER
        self.avoidance_state = "NORMAL" # NORMAL, AVOIDING_LEFT, AVOIDING_RIGHT
        self.avoidance_timer = 0.0
        self.target_offset_mm = 0.0
        self.current_offset_mm = 0.0 # 부드러운 차선 변경을 위한 변수

        self.LOOKAHEAD_BASE_Y = 500
        self.LOOKAHEAD_CURVE_GAIN = 8500.0
        self.K_STANLEY_BASE = 0.0020

        # ────────────── 아두이노 제어 연동 ──────────────
        # vehicle_status 수신 변수: [cur_v, cur_pos, cur_pwm, bat_j, bat_m]
        self.arduino_cur_v   = 0
        self.arduino_cur_pos = 0
        self.arduino_cur_pwm = 0
        self.arduino_bat_j   = 0
        self.arduino_bat_m   = 0
        self.last_cmd_time   = time.time()

        # vehicle_cmd 발행: [target_v, servo_angle]
        self.pub_cmd = self.create_publisher(
            Int32MultiArray, 'vehicle_cmd', 10
        )
        # vehicle_status 구독
        self.sub_status = self.create_subscription(
            Int32MultiArray, 'vehicle_status', self.status_callback,
            10, callback_group=self.cb_group
        )

        # 창 이름 설정
        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_original = "Original View (BEV Guide)"
        self.win_tuning = "Lane Tuning Panel"
        self.win_set_cam = "Set 1: Camera & BEV"
        self.win_set_lidar = "Set 2B: Lidar"
        self.win_info = "Status & Steering Info"
        self.win_mask = "Color Filter Mask (Debug)"
        self.win_lidar_radar = "LiDAR ROI Radar" 

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)
        cv2.namedWindow(self.win_original, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_original, 640, 480)
        cv2.namedWindow(self.win_tuning, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_tuning, 520, 750)
        cv2.namedWindow(self.win_set_cam, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_cam, 450, 400)
        cv2.namedWindow(self.win_set_lidar, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_lidar, 450, 260)
        cv2.namedWindow(self.win_info, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_info, 520, 480)
        cv2.namedWindow(self.win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_mask, 640, 360)
        cv2.namedWindow(self.win_lidar_radar, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_lidar_radar, 400, 400)

        self.clicked_point = None
        cv2.setMouseCallback(self.win_dashboard, self.mouse_callback_event)

        self.init_trackbars()
        self.ui_params = {}

    def mouse_callback_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def init_trackbars(self):
        w_tuning = self.win_tuning
        
        cv2.createTrackbar("Track Bg (0:Blk, 1:Wht)", w_tuning, 0, 1, lambda x: None) # 배경 반전 토글
        cv2.createTrackbar("Track Mode (0:A,1:L,2:R,3:Direct)", w_tuning, 3, 3, lambda x: None)
        cv2.createTrackbar("Center Offset (500=0)", w_tuning, 500, 1000, lambda x: None)

        # ────────── 아두이노 속도·서보 제어 트랙바 ──────────
        cv2.createTrackbar("Base Speed (0=STOP)", w_tuning, 0, 400, lambda x: None)
        cv2.createTrackbar("Servo Gain x100", w_tuning, 100, 200, lambda x: None)
        cv2.createTrackbar("Curve Speed Drop", w_tuning, 60, 100, lambda x: None)

        cv2.createTrackbar("Lane Color Min", w_tuning, 0, 179, lambda x: None)
        cv2.createTrackbar("Lane Color Max", w_tuning, 179, 179, lambda x: None)
        cv2.createTrackbar("Lane Vivid Min", w_tuning, 0, 255, lambda x: None)
        cv2.createTrackbar("Lane Vivid Max", w_tuning, 60, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Min", w_tuning, 190, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Max", w_tuning, 255, 255, lambda x: None)

        cv2.createTrackbar("Sliding Windows", w_tuning, 13, 20, lambda x: None)
        cv2.createTrackbar("Window Margin", w_tuning, 250, 400, lambda x: None) 
        cv2.createTrackbar("Lane Width Init", w_tuning, 650, 1200, lambda x: None)
        cv2.createTrackbar("Split Y (Near/Far)", w_tuning, 480, 720, lambda x: None)
        cv2.createTrackbar("Max Fit Dist Y", w_tuning, 426, 720, lambda x: None)
        cv2.createTrackbar("Cut Horizon Y", w_tuning, 0, 360, lambda x: None)

        w1 = self.win_set_cam
        cv2.createTrackbar("Use Undistort", w1, 1, 1, lambda x: None)
        cv2.createTrackbar("Cam Center X", w1, 479, 640, lambda x: None)
        cv2.createTrackbar("Cam Center Y", w1, 269, 480, lambda x: None)
        cv2.createTrackbar("FOV Omega", w1, 870, 2000, lambda x: None)
        cv2.createTrackbar("FOV Zoom", w1, 727, 2000, lambda x: None)
        cv2.createTrackbar("Center X Offset", w1, 500, 1000, lambda x: None)
        cv2.createTrackbar("View Top W", w1, 380, 2000, lambda x: None)
        cv2.createTrackbar("View Btm W", w1, 1450, 4000, lambda x: None)
        cv2.createTrackbar("View Top Y", w1, 260, 540, lambda x: None)
        cv2.createTrackbar("View Btm Y", w1, 400, 540, lambda x: None)

        w_lidar = self.win_set_lidar
        cv2.createTrackbar("Use Lidar", w_lidar, 1, 1, lambda x: None) 
        cv2.createTrackbar("Lidar Zoom", w_lidar, 500, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move X", w_lidar, 480, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move Y", w_lidar, 500, 1000, lambda x: None)
        cv2.createTrackbar("Warn Dist", w_lidar, 50, 200, lambda x: None)  
        cv2.createTrackbar("Warn Width", w_lidar, 20, 100, lambda x: None) 
        cv2.createTrackbar("Lidar Flip", w_lidar, 1, 1, lambda x: None)

    def fetch_all_trackbars(self):
        try:
            w_tuning = self.win_tuning
            w1 = self.win_set_cam
            w_lidar = self.win_set_lidar
            self.ui_params = {
                "track_bg": cv2.getTrackbarPos("Track Bg (0:Blk, 1:Wht)", w_tuning), # 신규 추가
                "use_lidar": cv2.getTrackbarPos("Use Lidar", w_lidar) == 1,
                "lidar_zoom": cv2.getTrackbarPos("Lidar Zoom", w_lidar) / 100.0, 
                "lidar_move_x": cv2.getTrackbarPos("Lidar Move X", w_lidar) - 500,
                "lidar_move_y": cv2.getTrackbarPos("Lidar Move Y", w_lidar) - 500,
                "warn_dist": cv2.getTrackbarPos("Warn Dist", w_lidar) / 100.0,  
                "warn_width": cv2.getTrackbarPos("Warn Width", w_lidar) / 100.0, 
                "lidar_flip": cv2.getTrackbarPos("Lidar Flip", w_lidar) == 1,

                "use_undistort": cv2.getTrackbarPos("Use Undistort", w1) == 1,
                "cx_cam": cv2.getTrackbarPos("Cam Center X", w1),
                "cy_cam": cv2.getTrackbarPos("Cam Center Y", w1),
                "omega": cv2.getTrackbarPos("FOV Omega", w1) / 1000.0 + 1e-5,
                "zoom": cv2.getTrackbarPos("FOV Zoom", w1) / 1000.0 + 0.01,
                "cx_offset": cv2.getTrackbarPos("Center X Offset", w1) - 500,
                "w_top": cv2.getTrackbarPos("View Top W", w1),
                "w_btm": cv2.getTrackbarPos("View Btm W", w1),
                "y_top": cv2.getTrackbarPos("View Top Y", w1),
                "y_btm": cv2.getTrackbarPos("View Btm Y", w1),

                "track_mode": cv2.getTrackbarPos("Track Mode (0:A,1:L,2:R,3:Direct)", w_tuning),
                "center_offset": cv2.getTrackbarPos("Center Offset (500=0)", w_tuning) - 500,

                # 아두이노 제어 파라미터
                "base_speed":       cv2.getTrackbarPos("Base Speed (0=STOP)", w_tuning),
                "servo_gain":       cv2.getTrackbarPos("Servo Gain x100", w_tuning) / 100.0,
                "curve_speed_drop": cv2.getTrackbarPos("Curve Speed Drop", w_tuning) / 100.0,

                "cut_y": cv2.getTrackbarPos("Cut Horizon Y", w_tuning),
                "fit_limit_y": cv2.getTrackbarPos("Max Fit Dist Y", w_tuning),
                "split_y": cv2.getTrackbarPos("Split Y (Near/Far)", w_tuning),
                "lane_width_init_px": cv2.getTrackbarPos("Lane Width Init", w_tuning),

                "hsv_lower": np.array([
                    cv2.getTrackbarPos("Lane Color Min", w_tuning),
                    cv2.getTrackbarPos("Lane Vivid Min", w_tuning),
                    cv2.getTrackbarPos("Lane Light Min", w_tuning)
                ]),
                "hsv_upper": np.array([
                    cv2.getTrackbarPos("Lane Color Max", w_tuning),
                    cv2.getTrackbarPos("Lane Vivid Max", w_tuning),
                    cv2.getTrackbarPos("Lane Light Max", w_tuning)
                ]),
                "nwindows": max(5, cv2.getTrackbarPos("Sliding Windows", w_tuning)),
                "margin": max(40, cv2.getTrackbarPos("Window Margin", w_tuning)),
            }
        except cv2.error:
            pass

    def generate_fov_map(self, w, h, cx, cy, omega, zoom):
        sc = max(w, h) / 2.0
        U, V = np.meshgrid(np.arange(w), np.arange(h))
        X = (U - (w / 2.0)) / (sc * zoom)
        Y = (V - (h / 2.0)) / (sc * zoom)
        R = np.sqrt(X**2 + Y**2)
        Theta = np.arctan2(Y, X)
        if omega < 1e-5:
            return U.astype(np.float32), V.astype(np.float32)
        Rd = (1.0 / omega) * np.arctan(2.0 * R * np.tan(omega / 2.0))
        map_x = (Rd * np.cos(Theta) * sc + cx).astype(np.float32)
        map_y = (Rd * np.sin(Theta) * sc + cy).astype(np.float32)
        return map_x, map_y

    def cam_callback(self, data: CompressedImage):
        if not self.is_running: return
        with self.data_lock:
            self.latest_compressed_data = data.data
            self.new_frame_available = True

    def lidar_callback(self, msg: LaserScan):
        with self.data_lock:
            self.latest_scan = msg

    def polyfit_with_rankcheck(self, y, x, deg=2):
        y = np.asarray(y, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        if y.size < deg + 1:
            return None, True
        
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", np.RankWarning)
                p = np.polyfit(y, x, deg)
                warned = any(issubclass(wi.category, np.RankWarning) for wi in w)
            return p, warned
        except Exception:
            return None, True

    def filter_mask_by_connected_components(self, mask_u8, fit_limit_y, split_y):
        if mask_u8 is None: return mask_u8
        h, w = mask_u8.shape[:2]
        if h == 0 or w == 0: return mask_u8
        if fit_limit_y > 0:
            mask_u8[:fit_limit_y, :] = 0
        bin01 = (mask_u8 > 0).astype(np.uint8)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(bin01, connectivity=8)
        if num <= 1: return mask_u8

        midx = w * 0.5
        left_cands = []
        right_cands = []
        for lab in range(1, num):
            x, y, ww, hh, area = stats[lab]
            if area < int(self.cc_min_area) or hh < int(self.cc_min_h) or ww > int(self.cc_max_w):
                continue
            aspect = float(ww) / float(hh + 1e-6)
            if aspect > float(self.cc_max_aspect): continue
            cx, cy = centroids[lab]
            if cx < midx:
                left_cands.append((area, lab))
            else:
                right_cands.append((area, lab))
        left_cands.sort(reverse=True)
        right_cands.sort(reverse=True)
        keep_left = set([lab for _, lab in left_cands[:int(self.cc_keep_top_per_side)]])
        keep_right = set([lab for _, lab in right_cands[:int(self.cc_keep_top_per_side)]])
        keep = keep_left | keep_right
        if len(keep) == 0: return np.zeros_like(mask_u8)
        out = np.zeros_like(mask_u8)
        for lab in keep:
            out[labels == lab] = 255
        return out

    def check_valid_lane(self, mask, y_pts, x_pts, min_pts=80, min_y_spread=60, max_curve=0.01, max_y_gap=None):
        if np.sum(mask) < int(min_pts): return False, None
        y = y_pts[mask].astype(np.float32)
        x = x_pts[mask].astype(np.float32)
        if y.size < int(min_pts): return False, None
        y_spread = float(np.max(y) - np.min(y))
        if y_spread < float(min_y_spread): return False, None

        order = np.argsort(y)
        y = y[order]
        x = x[order]

        if max_y_gap is not None and y.size >= int(min_pts):
            gaps = np.diff(y)
            if gaps.size > 0:
                max_gap = float(np.max(gaps))
                if max_gap > float(max_y_gap) and max_gap > 0.35 * y_spread:
                    cut = int(np.argmax(gaps) + 1)
                    y1, x1 = y[:cut], x[:cut]
                    y2, x2 = y[cut:], x[cut:]
                    y, x = (y2, x2) if y2.size > y1.size else (y1, x1)
                    if y.size < int(min_pts): return False, None
                    y_spread = float(np.max(y) - np.min(y))
                    if y_spread < float(min_y_spread): return False, None

        fit0, warned0 = self.polyfit_with_rankcheck(y, x, 2)
        if fit0 is None or warned0: return False, None
        if abs(fit0[0]) > float(max_curve): return False, None

        pred0 = fit0[0]*y*y + fit0[1]*y + fit0[2]
        res = x - pred0
        inlier = np.abs(res) < float(self.inlier_residual_px)
        if int(np.sum(inlier)) < int(min_pts): return False, None

        y2 = y[inlier]
        x2 = x[inlier]
        y2_spread = float(np.max(y2) - np.min(y2))
        if y2_spread < float(min_y_spread): return False, None

        fit, warned1 = self.polyfit_with_rankcheck(y2, x2, 2)
        if fit is None or warned1: return False, None
        if abs(fit[0]) > float(max_curve): return False, None
        return True, fit

    def eval_poly(self, fit, y):
        return fit[0]*y*y + fit[1]*y + fit[2]

    def stable_offset_refit(self, base_fit, y0, y1, d, sign):
        if base_fit is None: return None, None, None
        y0 = float(y0)
        y1 = float(y1)
        if y1 <= y0 + 2: return None, None, None
        new_fit = np.copy(base_fit)
        new_fit[2] += float(sign * d)
        return new_fit, y0, y1

    def gate_update_center(self, best_fit, new_fit, miss_count, status_now, status_prev):
        if new_fit is None:
            miss_count += 1
            if miss_count >= self.center_miss_limit:
                return None, miss_count
            return best_fit, miss_count
        if best_fit is None:
            return new_fit, 0
        da = abs(new_fit[0] - best_fit[0])
        dynamic_alpha = max(0.1, min(0.8, 0.8 - da * 50.0))
        smoothed_fit = dynamic_alpha * best_fit + (1.0 - dynamic_alpha) * new_fit
        return smoothed_fit, 0

    def status_callback(self, msg: Int32MultiArray):
        """아두이노 vehicle_status 수신: [cur_v, cur_pos, cur_pwm, bat_j, bat_m]"""
        if msg.data and len(msg.data) >= 5:
            self.arduino_cur_v   = msg.data[0]
            self.arduino_cur_pos = msg.data[1]
            self.arduino_cur_pwm = msg.data[2]
            self.arduino_bat_j   = msg.data[3]
            self.arduino_bat_m   = msg.data[4]

    def publish_vehicle_cmd(self, target_v: int, servo_angle: int):
        """아두이노 vehicle_cmd 발행: [target_v, servo_angle]"""
        msg = Int32MultiArray()
        msg.data = [int(target_v), int(np.clip(servo_angle, 0, 180))]
        self.pub_cmd.publish(msg)
        self.last_cmd_time = time.time()

    def run_gui_loop(self):
        while self.is_running and rclpy.ok():
            compressed_data = None
            scan_data = None
            
            with self.data_lock:
                if self.new_frame_available:
                    compressed_data = self.latest_compressed_data
                    self.new_frame_available = False
                scan_data = self.latest_scan

            self.fetch_all_trackbars()
            if not self.ui_params: continue
            up = self.ui_params

            # =========================================================
            # 🚀 LiDAR 장애물 감지 및 회피 방향 로직
            # =========================================================
            self.lidar_detected = False
            self.lidar_min_distance = 99.0
            self.obstacle_side = "NONE"

            if scan_data is not None and up["use_lidar"]:
                lidar_img_size = 600
                lidar_canvas = np.zeros((lidar_img_size, lidar_img_size, 3), dtype=np.uint8)
                
                lidar_scale = up["lidar_zoom"] * 100 
                roi_front = up["warn_dist"]
                roi_side = up["warn_width"]
                
                cx = lidar_img_size // 2 + int(up["lidar_move_x"])
                cy = lidar_img_size // 2 + 100 + int(up["lidar_move_y"])

                ranges = np.array(scan_data.ranges)
                angles = np.arange(scan_data.angle_min, scan_data.angle_max, scan_data.angle_increment)
                
                min_len = min(len(ranges), len(angles))
                r = ranges[:min_len]
                theta = angles[:min_len]

                valid_idx = (r > 0.05) & (r < 2.0) & (np.isfinite(r))
                r = r[valid_idx]
                theta = theta[valid_idx]

                lidar_rotation = np.pi if up["lidar_flip"] else 0.0
                final_theta = theta + lidar_rotation
                
                x_points = r * np.cos(final_theta) # x: 전방 거리
                y_points = r * np.sin(final_theta) # y: 좌우 거리

                for x, y in zip(x_points, y_points):
                    u = cx - int(y * lidar_scale) 
                    v = cy - int(x * lidar_scale)
                    
                    if 0 < x < roi_front and abs(y) < roi_side:
                        self.lidar_detected = True
                        if x < self.lidar_min_distance:
                            self.lidar_min_distance = x
                            # Y축 부호로 장애물이 차량 기준 왼쪽인지 오른쪽인지 판단
                            if y > 0.05:
                                self.obstacle_side = "LEFT"
                            elif y < -0.05:
                                self.obstacle_side = "RIGHT"
                            else:
                                self.obstacle_side = "CENTER"
                        
                        if 0 <= u < lidar_img_size and 0 <= v < lidar_img_size:
                            cv2.circle(lidar_canvas, (u, v), 2, (0, 0, 255), -1)
                    else:
                        if 0 <= u < lidar_img_size and 0 <= v < lidar_img_size:
                            cv2.circle(lidar_canvas, (u, v), 1, (0, 255, 0), -1)

                box_x1 = cx - int(roi_side * lidar_scale)
                box_x2 = cx + int(roi_side * lidar_scale)
                box_y1 = cy - int(roi_front * lidar_scale)
                box_y2 = cy 
                
                box_color = (0, 0, 255) if self.lidar_detected else (255, 255, 0)
                cv2.rectangle(lidar_canvas, (box_x1, box_y1), (box_x2, box_y2), box_color, 2)
                
                if self.lidar_detected:
                    dist_cm = self.lidar_min_distance * 100 
                    status_text = f"DIST: {dist_cm:.1f} cm"
                    cv2.putText(lidar_canvas, status_text, (cx - 100, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    cv2.putText(lidar_canvas, f"SIDE: {self.obstacle_side}", (cx - 100, cy + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                else:
                    cv2.putText(lidar_canvas, "SAFE ZONE", (cx - 100, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                cv2.circle(lidar_canvas, (cx, cy), 8, (255, 255, 255), -1)
                cv2.circle(lidar_canvas, (cx, cy-15), 4, (0, 0, 255), -1) 
                cv2.imshow(self.win_lidar_radar, lidar_canvas)

            # ---------------- 회피 상태 머신 ----------------
            current_time = time.time()
            if self.lidar_detected and self.lidar_min_distance < up["warn_dist"]:
                if self.avoidance_state == "NORMAL":
                    # 장애물이 우측에 있으면 좌측으로 1개 차로(450mm) 회피
                    if self.obstacle_side == "RIGHT":
                        self.avoidance_state = "AVOIDING_LEFT"
                        self.target_offset_mm = -self.REAL_LANE_WIDTH_MM
                    # 좌측이나 중앙에 있으면 우측으로 회피
                    else:
                        self.avoidance_state = "AVOIDING_RIGHT"
                        self.target_offset_mm = self.REAL_LANE_WIDTH_MM
                
                # 타이머 초기화 (장애물이 시야에 있는 동안 계속 유지)
                self.avoidance_timer = current_time
            
            # 장애물이 시야에서 사라진 후에도 3초간 차선 유지 (안전 복귀)
            if self.avoidance_state != "NORMAL":
                if current_time - self.avoidance_timer > 3.0: 
                    self.avoidance_state = "NORMAL"
                    self.target_offset_mm = 0.0
            
            # 부드러운 차선 변경을 위한 Low-pass filter 적용
            alpha_offset = 0.05
            self.current_offset_mm = (1.0 - alpha_offset) * self.current_offset_mm + alpha_offset * self.target_offset_mm

            # =========================================================
            if compressed_data is None:
                k = cv2.waitKey(1) & 0xFF
                if k == 27 or k == ord('q'):
                    self.is_running = False
                continue

            np_arr = np.frombuffer(compressed_data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None: continue

            h, w = raw.shape[:2]

            if self.learned_lane_width_mm is None:
                self.learned_lane_width_mm = up["lane_width_init_px"] * self.MM_PER_PX

            fov_params = (w, h, up["cx_cam"], up["cy_cam"], up["omega"], up["zoom"])
            if up["use_undistort"]:
                if self.prev_fov_params != fov_params:
                    self.map_x, self.map_y = self.generate_fov_map(*fov_params)
                    self.prev_fov_params = fov_params
                processed_raw = cv2.remap(raw, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            else:
                processed_raw = raw

            if up["y_top"] >= up["y_btm"]: up["y_top"] = max(0, up["y_btm"] - 5)
            up["w_top"] = max(10, up["w_top"])
            up["w_btm"] = max(10, up["w_btm"])

            cx_bev = w // 2
            shifted_cx_px = cx_bev + up["cx_offset"]
            half_top_px    = up["w_top"] / 2
            half_bottom_px = up["w_btm"] / 2

            src_pts = np.float32([
                [shifted_cx_px - half_top_px,    up["y_top"]],
                [shifted_cx_px + half_top_px,    up["y_top"]],
                [shifted_cx_px + half_bottom_px, up["y_btm"]],
                [shifted_cx_px - half_bottom_px, up["y_btm"]],
            ])

            if (up["w_top"], up["w_btm"], up["y_top"], up["y_btm"], up["cx_offset"]) != self.prev_bev_params:
                try:
                    self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
                    self.Minv = cv2.getPerspectiveTransform(self.dst_pts, src_pts)
                    self.prev_bev_params = (up["w_top"], up["w_btm"], up["y_top"], up["y_btm"], up["cx_offset"])
                except cv2.error: pass 

            if self.M is not None and np.all(np.isfinite(self.M)):
                final_view = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))
            else:
                final_view = processed_raw.copy()

            cut_y = min(int(up["cut_y"]), self.output_h - 20)
            fit_limit_y = int(max(up["fit_limit_y"], cut_y))
            fit_limit_y = min(fit_limit_y, self.output_h - 15)
            split_y = int(max(fit_limit_y + 5, min(up["split_y"], self.output_h - 5)))

            if cut_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, cut_y), (0, 0, 0), -1)

            out_img = final_view.copy()

            if self.clicked_point is not None:
                cxx, cyy = self.clicked_point
                self.clicked_point = None
                if 0 <= cxx < self.output_w and 0 <= cyy < self.output_h:
                    pixel_bgr = final_view[cyy, cxx]
                    pixel_hsv = cv2.cvtColor(np.uint8([[pixel_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
                    p_h, p_s, p_v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                    margin_h, margin_s, margin_v = 15, 50, 50
                    w_tuning = self.win_tuning
                    cv2.setTrackbarPos("Lane Color Min", w_tuning, max(0, p_h - margin_h))
                    cv2.setTrackbarPos("Lane Color Max", w_tuning, min(179, p_h + margin_h))
                    cv2.setTrackbarPos("Lane Vivid Min", w_tuning, max(0, p_s - margin_s))
                    cv2.setTrackbarPos("Lane Vivid Max", w_tuning, min(255, p_s + margin_s))
                    cv2.setTrackbarPos("Lane Light Min", w_tuning, max(0, p_v - margin_v))
                    cv2.setTrackbarPos("Lane Light Max", w_tuning, min(255, p_v + margin_v))

            # =========================================================
            # 🚀 노면 색상(Track Bg)에 따른 동적 컬러 필터링
            # =========================================================
            hsv = cv2.cvtColor(final_view, cv2.COLOR_BGR2HSV)
            
            if up["track_bg"] == 1:
                # [흰색 바닥 모드] -> 검정색 차선 찾기 + 노란색 경계선 유지
                v_threshold = up["hsv_lower"][2] # 'Lane Light Min' 트랙바를 검은색 임계값으로 사용
                
                # 검정선 마스크 (Value 값이 낮은 픽셀)
                lower_black = np.array([0, 0, 0])
                upper_black = np.array([179, 255, v_threshold])
                mask_black = cv2.inRange(hsv, lower_black, upper_black)
                
                # 노란색 경계선 마스크 (고정값)
                lower_yellow = np.array([15, 50, 50])
                upper_yellow = np.array([35, 255, 255])
                mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
                
                binary_mask = cv2.bitwise_or(mask_black, mask_yellow)
            else:
                # [검정 바닥 모드] -> 기존 트랙바 값 (흰색/노란색) 적용
                binary_mask = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])
            
            color_extracted = cv2.bitwise_and(final_view, final_view, mask=binary_mask)

            kernel = np.ones((5, 5), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
            binary_mask[:fit_limit_y, :] = 0
            binary_mask = self.filter_mask_by_connected_components(binary_mask, fit_limit_y, split_y)
            binary_warped = binary_mask // 255

            nonzero = binary_warped.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])
            base_margin = int(up["margin"])
            minpix = 40

            center_fit_near = None
            center_fit_far = None
            status_near = "NONE"
            status_far = "NONE"
            y0_near = y1_near = y0_far = y1_far = None

            max_allowed_margin = max(base_margin, 100)

            # ---------------- 자동 차선 추종 로직 ----------------
            if up["track_mode"] == 3:
                center_lane_inds_list = []
                use_sliding_window = True
                
                if self.best_center_near is not None:
                    raw_prev_fit = np.copy(self.best_center_near)
                    # 현재 오프셋 적용을 해제하고 원래 위치 기준으로 검색
                    raw_prev_fit[2] -= (float(up["center_offset"]) + (self.current_offset_mm * self.PX_PER_MM))
                    
                    expected_x = self.eval_poly(raw_prev_fit, nonzeroy)
                    curve_factor = abs(raw_prev_fit[0])
                    dynamic_lock_margin = int(base_margin + (curve_factor * 20000.0))
                    lock_margin = min(dynamic_lock_margin, max_allowed_margin + 50) 
                    
                    good_inds = ((nonzerox >= expected_x - lock_margin) & 
                                 (nonzerox <= expected_x + lock_margin)).nonzero()[0]
                    
                    if len(good_inds) > minpix * 2: 
                        center_lane_inds = good_inds
                        use_sliding_window = False 
                        status_near = "TARGET LOCKED"
                        status_far = "TARGET LOCKED"
                        
                        num_shade_pts = int(self.output_h - fit_limit_y)
                        if num_shade_pts > 2:
                            ploty_shade = np.linspace(fit_limit_y, self.output_h - 1, num_shade_pts)
                            fitx_shade = self.eval_poly(raw_prev_fit, ploty_shade)
                            window_img = np.zeros_like(out_img)
                            left_line = np.array([np.transpose(np.vstack([fitx_shade - lock_margin, ploty_shade]))])
                            right_line = np.array([np.flipud(np.transpose(np.vstack([fitx_shade + lock_margin, ploty_shade])))])
                            pts = np.int32(np.hstack((left_line, right_line)))
                            cv2.fillPoly(window_img, [pts[0]], (0, 70, 0)) 
                            out_img = cv2.addWeighted(out_img, 1, window_img, 0.4, 0)

                if use_sliding_window:
                    status_near = "SEARCHING (FULL)"
                    status_far = "SEARCHING (FULL)"
                    scan_start = int(self.output_h * 0.4)
                    histogram = np.sum(binary_warped[scan_start:, :], axis=0).astype(np.float32)
                    
                    hist_2d = histogram.reshape(1, -1)
                    smoothed_hist = cv2.GaussianBlur(hist_2d, (31, 1), 0).flatten()
                    
                    threshold = np.max(smoothed_hist) * 0.15
                    peaks = []
                    
                    for i in range(1, len(smoothed_hist) - 1):
                        if smoothed_hist[i] > threshold and smoothed_hist[i] >= smoothed_hist[i-1] and smoothed_hist[i] >= smoothed_hist[i+1]:
                            peaks.append(i)
                    
                    filtered_peaks = []
                    min_dist = 150 
                    for p in peaks:
                        if not filtered_peaks:
                            filtered_peaks.append(p)
                        else:
                            if p - filtered_peaks[-1] < min_dist:
                                if smoothed_hist[p] > smoothed_hist[filtered_peaks[-1]]:
                                    filtered_peaks[-1] = p
                            else:
                                filtered_peaks.append(p)
                    
                    if len(filtered_peaks) > 0:
                        mid_x = self.output_w / 2.0
                        best_x_base = min(filtered_peaks, key=lambda x: abs(x - mid_x))
                        
                        current_x = float(best_x_base)
                        nwindows = int(up["nwindows"])
                        window_height = int((self.output_h - fit_limit_y) // max(1, nwindows))
                        dx = 0.0
                        prev_x = current_x
                        
                        for window in range(nwindows):
                            win_y_low = self.output_h - (window + 1) * window_height
                            win_y_high = self.output_h - window * window_height
                            
                            dynamic_margin = min(int(base_margin + abs(dx) * 1.0), max_allowed_margin)
                            win_x_low = int(current_x - dynamic_margin)
                            win_x_high = int(current_x + dynamic_margin)
                            
                            cv2.rectangle(out_img, (win_x_low, win_y_low), (win_x_high, win_y_high), (0, 255, 255), 2)
                            
                            good_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                         (nonzerox >= win_x_low) & (nonzerox < win_x_high)).nonzero()[0]
                            
                            center_lane_inds_list.append(good_inds)
                            
                            if len(good_inds) > minpix:
                                new_x = float(np.median(nonzerox[good_inds]))
                                raw_dx = new_x - prev_x
                                dx = np.clip(raw_dx, -80.0, 80.0)
                                current_x = prev_x + dx
                                prev_x = current_x
                            else:
                                current_x += dx
                                
                        center_lane_inds = np.concatenate(center_lane_inds_list) if len(center_lane_inds_list) > 0 else np.array([], dtype=np.int64)
                
                if 'center_lane_inds' in locals() and len(center_lane_inds) > 0:
                    cx_pts = nonzerox[center_lane_inds]
                    cy_pts = nonzeroy[center_lane_inds]
                    out_img[cy_pts, cx_pts] = [0, 255, 255] 
                    
                    mask_near = cy_pts >= split_y
                    mask_far = (cy_pts < split_y) & (cy_pts >= fit_limit_y)
                    
                    valid_center_near, center_fit_near_raw = self.check_valid_lane(mask_near, cy_pts, cx_pts, min_pts=40, min_y_spread=30, max_curve=0.25)
                    valid_center_far, center_fit_far_raw = self.check_valid_lane(mask_far, cy_pts, cx_pts, min_pts=50, min_y_spread=40, max_curve=0.25)
                    
                    if valid_center_near:
                        center_fit_near = center_fit_near_raw
                        y0_near, y1_near = float(split_y), float(self.output_h - 1)
                    else:
                        status_near = "LOST"
                    
                    if valid_center_far:
                        center_fit_far = center_fit_far_raw
                        y0_far, y1_far = float(fit_limit_y), float(split_y - 1)
                    else:
                        status_far = "LOST"

            else:
                scan_start = int(self.output_h * 0.4)
                histogram = np.sum(binary_warped[scan_start:, :], axis=0)
                midpoint = int(histogram.shape[0] // 2)

                leftx_base = int(np.argmax(histogram[:midpoint]))
                rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

                nwindows = int(up["nwindows"])
                window_height = int((self.output_h - fit_limit_y) // max(1, nwindows))

                leftx_current = float(leftx_base)
                rightx_current = float(rightx_base)
                min_safe_dist = 200
                left_lane_inds_list = []
                right_lane_inds_list = []
                left_dx = right_dx = 0.0
                prev_leftx = leftx_current
                prev_rightx = rightx_current

                for window in range(nwindows):
                    win_y_low = self.output_h - (window + 1) * window_height
                    win_y_high = self.output_h - window * window_height
                    
                    dynamic_margin_l = min(int(base_margin + abs(left_dx) * 1.0), max_allowed_margin)
                    dynamic_margin_r = min(int(base_margin + abs(right_dx) * 1.0), max_allowed_margin)
                    
                    win_xleft_low = int(leftx_current - dynamic_margin_l)
                    win_xleft_high = int(leftx_current + dynamic_margin_l)
                    win_xright_low = int(rightx_current - dynamic_margin_r)
                    win_xright_high = int(rightx_current + dynamic_margin_r)
                    current_mid = (leftx_current + rightx_current) / 2.0
                    win_xleft_high = min(win_xleft_high, int(current_mid - 20))
                    win_xright_low = max(win_xright_low, int(current_mid + 20))

                    cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
                    cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)

                    good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                      (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
                    good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                       (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

                    left_lane_inds_list.append(good_left_inds)
                    right_lane_inds_list.append(good_right_inds)

                    found_l = len(good_left_inds) > minpix
                    found_r = len(good_right_inds) > minpix

                    if found_l:
                        new_lx = float(np.median(nonzerox[good_left_inds]))
                        raw_dx_l = new_lx - prev_leftx
                        left_dx = np.clip(raw_dx_l, -80.0, 80.0)
                        leftx_current = prev_leftx + left_dx
                        prev_leftx = leftx_current
                    else:
                        leftx_current += left_dx

                    if found_r:
                        new_rx = float(np.median(nonzerox[good_right_inds]))
                        raw_dx_r = new_rx - prev_rightx
                        right_dx = np.clip(raw_dx_r, -80.0, 80.0)
                        rightx_current = prev_rightx + right_dx
                        prev_rightx = rightx_current
                    else:
                        rightx_current += right_dx

                    if found_l and not found_r:
                        rightx_current = leftx_current + self.learned_lane_width_mm * self.PX_PER_MM
                    elif found_r and not found_l:
                        leftx_current = rightx_current - self.learned_lane_width_mm * self.PX_PER_MM

                    leftx_current = float(np.clip(leftx_current, 0, self.output_w - 1))
                    rightx_current = float(np.clip(rightx_current, 0, self.output_w - 1))

                    if (rightx_current - leftx_current) < min_safe_dist:
                        mid = (leftx_current + rightx_current) / 2.0
                        leftx_current = float(np.clip(mid - min_safe_dist / 2.0, 0, self.output_w - 1))
                        rightx_current = float(np.clip(mid + min_safe_dist / 2.0, 0, self.output_w - 1))

                left_lane_inds = np.concatenate(left_lane_inds_list) if len(left_lane_inds_list) > 0 else np.array([], dtype=np.int64)
                right_lane_inds = np.concatenate(right_lane_inds_list) if len(right_lane_inds_list) > 0 else np.array([], dtype=np.int64)

                leftx = nonzerox[left_lane_inds] if len(left_lane_inds) > 0 else np.array([])
                lefty = nonzeroy[left_lane_inds] if len(left_lane_inds) > 0 else np.array([])
                rightx = nonzerox[right_lane_inds] if len(right_lane_inds) > 0 else np.array([])
                righty = nonzeroy[right_lane_inds] if len(right_lane_inds) > 0 else np.array([])

                mask_l_near = lefty >= split_y
                mask_r_near = righty >= split_y
                mask_l_far = (lefty < split_y) & (lefty >= fit_limit_y)
                mask_r_far = (righty < split_y) & (righty >= fit_limit_y)

                valid_l_near, l_fit_near = self.check_valid_lane(mask_l_near, lefty, leftx, min_pts=40, min_y_spread=30, max_curve=0.25)
                valid_r_near, r_fit_near = self.check_valid_lane(mask_r_near, righty, rightx, min_pts=40, min_y_spread=30, max_curve=0.25)
                valid_l_far, l_fit_far = self.check_valid_lane(mask_l_far, lefty, leftx, min_pts=50, min_y_spread=40, max_curve=0.25, max_y_gap=45.0)
                valid_r_far, r_fit_far = self.check_valid_lane(mask_r_far, righty, rightx, min_pts=50, min_y_spread=40, max_curve=0.25, max_y_gap=45.0)

                if up["track_mode"] == 1:
                    valid_r_near = False; valid_r_far = False
                elif up["track_mode"] == 2:
                    valid_l_near = False; valid_l_far = False

                if valid_l_near and valid_r_near:
                    y_mid = float((split_y + (self.output_h - 1)) / 2.0)
                    l_x_mid = self.eval_poly(l_fit_near, y_mid)
                    r_x_mid = self.eval_poly(r_fit_near, y_mid)
                    detected_width_px = float(abs(r_x_mid - l_x_mid))
                    detected_width_mm = detected_width_px * self.MM_PER_PX
                    if 300.0 < detected_width_mm < 600.0:
                        self.learned_lane_width_mm = 0.95 * self.learned_lane_width_mm + 0.05 * detected_width_mm

                if valid_l_near and valid_r_near:
                    center_fit_near = (l_fit_near + r_fit_near) / 2.0
                    status_near = "BOTH"
                    y0_near, y1_near = float(split_y), float(self.output_h - 1)
                elif valid_l_near:
                    y0 = float(np.min(lefty[mask_l_near]))
                    y1 = float(np.max(lefty[mask_l_near]))
                    d_px = self.learned_lane_width_mm * self.PX_PER_MM / 2.0
                    center_fit_near, y0_near, y1_near = self.stable_offset_refit(l_fit_near, y0, y1, d_px, sign=+1)
                    status_near = "LEFT ONLY"
                elif valid_r_near:
                    y0 = float(np.min(righty[mask_r_near]))
                    y1 = float(np.max(righty[mask_r_near]))
                    d_px = self.learned_lane_width_mm * self.PX_PER_MM / 2.0
                    center_fit_near, y0_near, y1_near = self.stable_offset_refit(r_fit_near, y0, y1, d_px, sign=-1)
                    status_near = "RIGHT ONLY"

                if valid_l_far and valid_r_far:
                    center_fit_far = (l_fit_far + r_fit_far) / 2.0
                    status_far = "BOTH"
                    y0_far, y1_far = float(fit_limit_y), float(split_y - 1)
                elif valid_l_far:
                    y0 = float(np.min(lefty[mask_l_far]))
                    y1 = float(np.max(lefty[mask_l_far]))
                    d_px = self.learned_lane_width_mm * self.PX_PER_MM / 2.0
                    center_fit_far, y0_far, y1_far = self.stable_offset_refit(l_fit_far, y0, y1, d_px, sign=+1)
                    status_far = "LEFT ONLY"
                elif valid_r_far:
                    y0 = float(np.min(righty[mask_r_far]))
                    y1 = float(np.max(righty[mask_r_far]))
                    d_px = self.learned_lane_width_mm * self.PX_PER_MM / 2.0
                    center_fit_far, y0_far, y1_far = self.stable_offset_refit(r_fit_far, y0, y1, d_px, sign=-1)
                    status_far = "RIGHT ONLY"

                if len(left_lane_inds) > 0: out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [0, 0, 255]
                if len(right_lane_inds) > 0: out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [255, 0, 0]

            # =========================================================
            # 공통 오프셋 적용 (UI 수동 입력 + LiDAR 회피 오프셋 결합)
            # =========================================================
            user_offset_px = float(up["center_offset"])
            avoidance_offset_px = self.current_offset_mm * self.PX_PER_MM # 회피 기동 오프셋
            
            total_offset_px = user_offset_px + avoidance_offset_px
            
            if center_fit_near is not None: center_fit_near[2] += total_offset_px
            if center_fit_far is not None: center_fit_far[2] += total_offset_px

            self.best_center_near, self.miss_center_near = self.gate_update_center(
                self.best_center_near, center_fit_near, self.miss_center_near, status_near, self.prev_status_near)
            self.best_center_far, self.miss_center_far = self.gate_update_center(
                self.best_center_far, center_fit_far, self.miss_center_far, status_far, self.prev_status_far)
            self.prev_status_near = status_near
            self.prev_status_far = status_far

            # ────────────── 그리기 ──────────────
            ploty_near = np.linspace(split_y, self.output_h - 1, max(2, int(self.output_h - split_y)))
            ploty_far = np.linspace(fit_limit_y, split_y - 1, max(2, int(split_y - fit_limit_y)))

            if self.best_center_near is not None and y0_near is not None and y1_near is not None:
                py = ploty_near[(ploty_near >= y0_near) & (ploty_near <= y1_near)]
                if py.size >= 2:
                    c_fitx_near = self.eval_poly(self.best_center_near, py)
                    cv2.polylines(out_img, [np.int32(np.vstack([c_fitx_near, py]).T)], False, (0, 255, 255), 5)
            if self.best_center_far is not None and y0_far is not None and y1_far is not None:
                py = ploty_far[(ploty_far >= y0_far) & (ploty_far <= y1_far)]
                if py.size >= 2:
                    c_fitx_far = self.eval_poly(self.best_center_far, py)
                    cv2.polylines(out_img, [np.int32(np.vstack([c_fitx_far, py]).T)], False, (0, 255, 255), 5)

            cv2.line(out_img, (0, fit_limit_y), (self.output_w, fit_limit_y), (0, 0, 255), 2)
            cv2.putText(out_img, "MAX FIT LIMIT", (20, max(20, fit_limit_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.line(out_img, (0, split_y), (self.output_w, split_y), (0, 255, 255), 2)
            cv2.putText(out_img, "SPLIT Y (Near / Far)", (20, max(20, split_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1 / dt if dt > 0 else 0)
            cv2.rectangle(out_img, (0, 0), (self.output_w, 60), (20, 20, 20), -1)
            cv2.putText(out_img, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

            # ────────────── Steering + mm 단위 계산 ──────────────
            fit_to_use = self.best_center_near if self.best_center_near is not None else self.best_center_far
            steer_angle = 0.0
            y_eval = float(split_y)
            crosstrack_error_mm = 0.0
            
            lane_side_status = "UNKNOWN"
            tracking_status = "LOST LANE"

            if fit_to_use is not None:
                raw_curve = abs(fit_to_use[0])
                self.filtered_curve = 0.9 * self.filtered_curve + 0.1 * raw_curve
                dynamic_y_eval = max(float(split_y)-80, self.LOOKAHEAD_BASE_Y - (self.filtered_curve * self.LOOKAHEAD_CURVE_GAIN))
                y_eval = float(dynamic_y_eval)

                center_x_px = self.eval_poly(fit_to_use, y_eval)
                center_x_mm = (center_x_px - self.output_w / 2.0) * self.MM_PER_PX
                vehicle_center_mm = 0.0
                crosstrack_error_mm = center_x_mm - vehicle_center_mm
                
                base_x_px = self.eval_poly(fit_to_use, self.output_h - 1)
                if base_x_px < (self.output_w / 2.0):
                    lane_side_status = "LEFT LANE"
                else:
                    lane_side_status = "RIGHT LANE"

                if abs(crosstrack_error_mm) <= 150.0:
                    tracking_status = "GOOD (Stable)"
                elif abs(crosstrack_error_mm) <= 300.0:
                    tracking_status = "WARNING (Slight drift)"
                else:
                    tracking_status = "POOR (Unstable)"

                tangent_slope = 2 * fit_to_use[0] * y_eval + fit_to_use[1]
                heading_error_deg = np.degrees(np.arctan(-tangent_slope))

                k_stanley = self.K_STANLEY_BASE * (1.0 - min(0.6, raw_curve * 40.0))
                eps = 1e-3
                stanley_term = np.arctan((k_stanley * crosstrack_error_mm) / (1.0 + eps))
                raw_steer = heading_error_deg + np.degrees(stanley_term)

                self.kf_center_x.update(center_x_px)
                steer_angle = self.kf_steer.update(np.clip(raw_steer, -35.0, 35.0))

                steer_alpha_dynamic = 0.68 + 0.22 * (1.0 - min(1.0, self.filtered_curve * 30.0))
                self.filtered_steer_angle = steer_alpha_dynamic * self.filtered_steer_angle + (1.0 - steer_alpha_dynamic) * steer_angle
                steer_angle = float(np.clip(self.filtered_steer_angle, -35.0, 35.0))

            # ────────────── 아두이노로 명령 발행 ──────────────
            base_speed    = up.get("base_speed", 0)
            servo_gain    = up.get("servo_gain", 1.0)
            curve_drop    = up.get("curve_speed_drop", 0.6)

            # 서보 각도: 중앙 90°, steer_angle 부호 확인 후 조정
            # 좌회전 steer_angle < 0 → 서보 < 90, 우회전 > 0 → 서보 > 90
            servo_angle = int(round(90.0 + steer_angle * servo_gain))

            # 속도 제어: 곡률·장애물에 따라 감속
            curve_factor = 1.0 - curve_drop * min(1.0, self.filtered_curve * 80.0)
            if self.avoidance_state != "NORMAL":
                curve_factor = min(curve_factor, 0.5)   # 회피 중 50% 감속
            if self.lidar_detected and self.lidar_min_distance < 0.25:
                target_v = 0                             # 25cm 이내 긴급 정지
            elif fit_to_use is None:
                target_v = 0                             # 차선 소실 시 정지
            else:
                target_v = int(round(base_speed * curve_factor))

            self.publish_vehicle_cmd(target_v, servo_angle)

            # ────────────── 정보 UI ──────────────
            ui_w, ui_h = 520, 520 # UI 창 세로 길이 살짝 증가
            ui_img = np.zeros((ui_h, ui_w, 3), dtype=np.uint8)
            ui_img[:] = (30, 30, 30)

            # 장애물 회피 상태에 따른 UI 강조
            if self.avoidance_state != "NORMAL":
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 140, 255), -1) # 주황색 (회피 기동 중)
                cv2.putText(ui_img, f"DODGING: {self.avoidance_state}", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            elif self.lidar_detected:
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 0, 255), -1)
                cv2.putText(ui_img, f"OBSTACLE! Side: {self.obstacle_side}", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 100, 0), -1)
                cv2.putText(ui_img, "PATH CLEAR", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            bg_text = "WHITE Track (Black lines)" if up["track_bg"] == 1 else "BLACK Track (White/Yellow lines)"
            cv2.putText(ui_img, f"Color Filter: {bg_text}", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

            mode_texts = ["Auto (Both)", "Left Only", "Right Only", "Auto Target"]
            cv2.putText(ui_img, f"Target Mode: {mode_texts[up['track_mode']]}", (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(ui_img, f"Manual Offset: {user_offset_px * self.MM_PER_PX:+.1f} mm", (15, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

            if self.best_center_near is not None:
                cv2.putText(ui_img, f"[NEAR] Mode: {status_near}", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            else:
                cv2.putText(ui_img, "[NEAR] Lost Line!", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            if self.best_center_far is not None:
                cv2.putText(ui_img, f"[FAR] Mode: {status_far}", (15, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            else:
                cv2.putText(ui_img, "[FAR] Lost Line!", (15, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            start_y = 300
            cv2.putText(ui_img, f"STEER (KF) : {steer_angle:+6.2f} deg", (15, start_y), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,255), 2)
            cv2.putText(ui_img, f"Lookahead Y : {int(y_eval)} px", (15, start_y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,255), 1)
            cv2.putText(ui_img, f"Cross Err : {crosstrack_error_mm:+7.1f} mm", (15, start_y+60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,220,255), 1)
            cv2.putText(ui_img, f"Lane Width: {self.learned_lane_width_mm:.1f} mm", (15, start_y+90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100,255,255), 1)

            cv2.putText(ui_img, f"Detected Side: {lane_side_status}", (15, start_y+130), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 150, 200), 2)

            tracking_color = (0, 255, 0)
            if "WARNING" in tracking_status: tracking_color = (0, 255, 255)
            elif "POOR" in tracking_status or "LOST" in tracking_status: tracking_color = (0, 0, 255)

            cv2.putText(ui_img, f"Tracking: {tracking_status}", (15, start_y+160), cv2.FONT_HERSHEY_DUPLEX, 0.7, tracking_color, 2)

            # ────────── 아두이노 텔레메트리 표시 ──────────
            sep_y = start_y + 200
            cv2.line(ui_img, (10, sep_y), (ui_w - 10, sep_y), (80, 80, 80), 1)
            cv2.putText(ui_img, "── Arduino Telemetry ──", (15, sep_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

            # 발행 중인 명령값 표시
            cv2.putText(ui_img, f"CMD  speed : {target_v:4d}   servo: {servo_angle:3d} deg",
                        (15, sep_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 180), 2)
            cv2.putText(ui_img, f"FB   speed : {self.arduino_cur_v:4d}   pwm: {self.arduino_cur_pwm:5d}",
                        (15, sep_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 255, 100), 1)

            # 배터리 전압 표시 (ADC 원시값, 600 ≈ 임계치)
            bat_j_color = (0, 255, 0) if self.arduino_bat_j >= 600 else (0, 0, 255)
            bat_m_color = (0, 255, 0) if self.arduino_bat_m >= 600 else (0, 0, 255)
            cv2.putText(ui_img, f"BAT  Jetson: {self.arduino_bat_j:4d}",
                        (15, sep_y + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.62, bat_j_color, 1)
            cv2.putText(ui_img, f"BAT  Motor : {self.arduino_bat_m:4d}",
                        (15, sep_y + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.62, bat_m_color, 1)

            cv2.imshow(self.win_info, ui_img)
            
            original_display = processed_raw.copy()
            src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
            cv2.polylines(original_display, [src_pts_int], True, (0, 255, 0), 2)

            cv2.imshow(self.win_original, original_display)
            cv2.imshow(self.win_dashboard, out_img)
            cv2.imshow(self.win_mask, color_extracted)

            k = cv2.waitKey(1) & 0xFF
            if k == 27 or k == ord('q'):
                self.is_running = False

        try:
            cv2.destroyAllWindows()
        except:
            pass

    def shutdown(self):
        self.is_running = False

def main():
    rclpy.init()
    node = DriverDashboardHorizon()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        node.run_gui_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()