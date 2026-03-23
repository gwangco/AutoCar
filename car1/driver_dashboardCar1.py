import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, LaserScan
from std_msgs.msg import Int32MultiArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

import cv2
import numpy as np
import time
import threading
import json
import os
import warnings
warnings.simplefilter('ignore', np.RankWarning)

class DriverDashboardHorizon(Node):
    def __init__(self):
        super().__init__('driver_dashboard_horizon')

        # ────────────── 실제 경기 규정 치수 (mm 단위) ──────────────
        self.REAL_LANE_WIDTH_MM    = 450.0          # 규정에 따른 1차로 폭
        self.REAL_BOUNDARY_WIDTH   = 50.0           # 노란색 경계선 폭
        self.REAL_TOTAL_WIDTH_MM   = 1350.0         # 3차로 기준 최대 폭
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
            CompressedImage, 'image_raw/compressed1', self.cam_callback,
            qos_profile, callback_group=self.cb_group
        )
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan1', self.lidar_callback,
            qos_profile, callback_group=self.cb_group
        )

        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(False) 

        self.map_x = None
        self.map_y = None
        self.prev_fov_params = None

        self.output_w = 1280
        self.output_h = 720
        self.proc_w = 640
        self.proc_h = 360
        self.proc_scale = self.proc_w / self.output_w
        self.proc_PX_PER_MM = self.PX_PER_MM * self.proc_scale
        self.proc_MM_PER_PX = 1.0 / self.proc_PX_PER_MM
        self.dst_pts = np.float32([[0, 0], [self.output_w, 0], [self.output_w, self.output_h], [0, self.output_h]])
        self.dst_pts_proc = np.float32([[0, 0], [self.proc_w, 0], [self.proc_w, self.proc_h], [0, self.proc_h]])

        self.latest_decoded_frame = None 
        self.new_frame_available = False

        self.M = np.eye(3, dtype=np.float32)
        self.M_proc = np.eye(3, dtype=np.float32)
        self.Minv = np.eye(3, dtype=np.float32)
        self.prev_bev_params = None

        self.fps = 0.0
        self.prev_time = time.time()

        self._ui_img   = np.zeros((850, 600, 3), dtype=np.uint8)

        self.best_center_near = None
        self.alpha = 0.60
        self.learned_lane_width_mm = None          
        
        self.miss_center_near = 0
        self.center_miss_limit = 12
        self.prev_status_near = "NONE"

        self.inlier_residual_px = 40.0

        self.cc_min_area = 15
        self.cc_min_h = 4
        self.cc_max_w = 800
        self.cc_max_aspect = 15.0
        self.cc_keep_top_per_side = 12

        self.latest_scan = None
        self.new_lidar_available = False 
        self.last_lidar_time = time.time()
        self.lidar_detected = False
        self.lidar_min_distance = 99.0
        self.obstacle_side = "NONE"
        self.avoidance_state = "NORMAL"
        self.avoidance_timer = 0.0
        self.target_offset_mm = 0.0
        self.current_offset_mm = 0.0
        self.lidar_canvas = np.zeros((600, 600, 3), dtype=np.uint8) 

        self.arduino_cur_v   = 0
        self.arduino_cur_pos = 0
        self.arduino_cur_pwm = 0
        self.arduino_bat_j   = 0
        self.arduino_bat_m   = 0

        self.KICKSTART_SPEED    = 600
        self.KICKSTART_DURATION = 0.15
        self.DEAD_ZONE          = 0.0
        self._kickstart_until   = 0.0
        self._prev_target_v     = 0

        self.RAMP_DURATION    = 0.0
        self._start_mode      = False
        self._ramp_start_t    = 0.0
        self._ramp_start_spd  = 0
        self._ramp_target_spd = 0
        self._driving         = False

        self.prev_servo_angle = 90.0

        self.global_lane_state = "RIGHT_LOCK"
        
        self.locked_lx = None
        self.locked_rx = None
        self.prev_internal_mode = -1

        self.mode_offsets = {0: 0, 1: 0, 2: 0, 3: 0}
        self.current_active_mode = -1
        self.is_track_reversed = False  
        self.internal_offset = 0.0

        self.show_ui = True 

        # =========================================================================
        # 0: AUTO (양쪽), 1: LEFT (왼쪽차선), 2: RIGHT (오른쪽차선), 3: DIRECT
        # =========================================================================
        self.system_driving_mode = 3  # 현재 기본 세팅
        
        # =========================================================================
        # 현재 제대로 주행하고 있는지(안정성) 판별하는 상태 변수
        # =========================================================================
        self.is_driving_well = False
        self.well_driving_tolerance_mm = 80.0  

        self.pub_cmd = self.create_publisher(Int32MultiArray, 'vehicle_cmd1', 10)
        self.sub_status = self.create_subscription(
            Int32MultiArray, 'vehicle_status1', self.status_callback,
            10, callback_group=self.cb_group
        )

        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_original = "Original View (BEV Guide)"
        self.win_tuning = "Lane Tuning Panel"
        self.win_set_cam = "Set 1: Camera & BEV"
        self.win_set_lidar = "Set 2B: Lidar"
        self.win_motor = "Set 3: Motor Control"
        self.win_info = "Status & Telemetry Dashboard" 
        self.win_mask = "Color Filter Mask (Debug)"
        self.win_lidar_radar = "LiDAR ROI Radar" 

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)
        cv2.namedWindow(self.win_original, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_original, 640, 480)
        cv2.namedWindow(self.win_tuning, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_tuning, 520, 600)
        cv2.namedWindow(self.win_set_cam, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_cam, 450, 400)
        cv2.namedWindow(self.win_set_lidar, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_lidar, 450, 260)
        cv2.namedWindow(self.win_motor, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_motor, 450, 180)
        cv2.namedWindow(self.win_info, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_info, 600, 850) 
        cv2.namedWindow(self.win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_mask, 640, 360)
        cv2.namedWindow(self.win_lidar_radar, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_lidar_radar, 400, 400)

        self.clicked_point = None
        cv2.setMouseCallback(self.win_dashboard, self.mouse_callback_event)

        self.init_trackbars()
        self.load_trackbars()
        self.ui_params = {}

        self.is_color_calibrated = False   
        self.auto_hsv_lower = None         
        self.auto_hsv_upper = None         

    def mouse_callback_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def init_trackbars(self):
        w_tuning = self.win_tuning

        cv2.createTrackbar("Track Bg (0:Blk, 1:Wht)", w_tuning, 0, 1, lambda x: None)
        cv2.createTrackbar("Track Mode (0:A,1:L,2:R,3:Direct)", w_tuning, 2, 3, lambda x: None) 
        cv2.createTrackbar("Center Offset (500=0)", w_tuning, 500, 1000, lambda x: None)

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

        cv2.createTrackbar("Alpha Gain x1000", w_tuning, 20, 2000, lambda x: None)
        cv2.createTrackbar("Beta Gain x1000",  w_tuning, 500, 5000, lambda x: None)
        # ▼ [2차항(곡률) 기반 피드포워드 제어 추가]
        cv2.createTrackbar("Gamma Gain x1000", w_tuning, 0, 5000, lambda x: None)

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

        w_motor = self.win_motor
        cv2.createTrackbar("Base Speed x100 (0=STOP)", w_motor, 0, 50, lambda x: None)
        cv2.createTrackbar("Servo Gain x100", w_motor, 100, 200, lambda x: None)
        cv2.createTrackbar("Curve Speed Drop %", w_motor, 60, 100, lambda x: None)
        cv2.createTrackbar("Dead Zone x100", w_motor, 12, 30, lambda x: None)
        cv2.createTrackbar("Servo Trim (100=center)", w_motor, 100, 120, lambda x: None)

    def fetch_all_trackbars(self):
        try:
            w_tuning = self.win_tuning
            w1       = self.win_set_cam
            w_lidar  = self.win_set_lidar
            w_motor  = self.win_motor
            self.ui_params = {
                "use_lidar":    cv2.getTrackbarPos("Use Lidar",    w_lidar) == 1,
                "lidar_zoom":   cv2.getTrackbarPos("Lidar Zoom",   w_lidar) / 100.0,
                "lidar_move_x": cv2.getTrackbarPos("Lidar Move X", w_lidar) - 500,
                "lidar_move_y": cv2.getTrackbarPos("Lidar Move Y", w_lidar) - 500,
                "warn_dist":    cv2.getTrackbarPos("Warn Dist",    w_lidar) / 100.0,
                "warn_width":   cv2.getTrackbarPos("Warn Width",   w_lidar) / 100.0,
                "lidar_flip":   cv2.getTrackbarPos("Lidar Flip",   w_lidar) == 1,

                "use_undistort": cv2.getTrackbarPos("Use Undistort",  w1) == 1,
                "cx_cam":        cv2.getTrackbarPos("Cam Center X",   w1),
                "cy_cam":        cv2.getTrackbarPos("Cam Center Y",   w1),
                "omega":         cv2.getTrackbarPos("FOV Omega",      w1) / 1000.0 + 1e-5,
                "zoom":          cv2.getTrackbarPos("FOV Zoom",       w1) / 1000.0 + 0.01,
                "cx_offset":     cv2.getTrackbarPos("Center X Offset",w1) - 500,
                "w_top":         cv2.getTrackbarPos("View Top W",     w1),
                "w_btm":         cv2.getTrackbarPos("View Btm W",     w1),
                "y_top":         cv2.getTrackbarPos("View Top Y",     w1),
                "y_btm":         cv2.getTrackbarPos("View Btm Y",     w1),

                "track_bg":    cv2.getTrackbarPos("Track Bg (0:Blk, 1:Wht)",               w_tuning),
                "center_offset":cv2.getTrackbarPos("Center Offset (500=0)",               w_tuning) - 500,
                "cut_y":        cv2.getTrackbarPos("Cut Horizon Y",    w_tuning),
                "fit_limit_y":  cv2.getTrackbarPos("Max Fit Dist Y",   w_tuning),
                "split_y":      cv2.getTrackbarPos("Split Y (Near/Far)",w_tuning), 
                "lane_width_init_px": cv2.getTrackbarPos("Lane Width Init", w_tuning),
                "hsv_lower": np.array([
                    cv2.getTrackbarPos("Lane Color Min",  w_tuning),
                    cv2.getTrackbarPos("Lane Vivid Min",  w_tuning),
                    cv2.getTrackbarPos("Lane Light Min",  w_tuning),
                ]),
                "hsv_upper": np.array([
                    cv2.getTrackbarPos("Lane Color Max",  w_tuning),
                    cv2.getTrackbarPos("Lane Vivid Max",  w_tuning),
                    cv2.getTrackbarPos("Lane Light Max",  w_tuning),
                ]),
                "nwindows": max(5, cv2.getTrackbarPos("Sliding Windows", w_tuning)),
                "margin":   max(40, cv2.getTrackbarPos("Window Margin",  w_tuning)),

                "alpha_gain": cv2.getTrackbarPos("Alpha Gain x1000", w_tuning) / 1000.0,
                "beta_gain":  cv2.getTrackbarPos("Beta Gain x1000",  w_tuning) / 1000.0,
                # ▼ [2차항(곡률) 기반 피드포워드 제어 추가]
                "gamma_gain": cv2.getTrackbarPos("Gamma Gain x1000", w_tuning) / 1000.0,

                "base_speed":       cv2.getTrackbarPos("Base Speed x100 (0=STOP)", w_motor) * 100,
                "servo_gain":       cv2.getTrackbarPos("Servo Gain x100",          w_motor) / 100.0,
                "curve_speed_drop": cv2.getTrackbarPos("Curve Speed Drop %",       w_motor) / 100.0,
                "dead_zone":        cv2.getTrackbarPos("Dead Zone x100",             w_motor) * 100,
                "servo_trim":       cv2.getTrackbarPos("Servo Trim (100=center)",   w_motor) - 100,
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
        np_arr = np.frombuffer(data.data, np.uint8)
        decoded = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if decoded is not None:
            with self.data_lock:
                self.latest_decoded_frame = decoded
                self.new_frame_available = True

    def lidar_callback(self, msg: LaserScan):
        with self.data_lock:
            self.latest_scan = msg
            self.new_lidar_available = True 
            self.last_lidar_time = time.time()

    def polyfit_with_rankcheck(self, y, x, deg=2):
        y = np.asarray(y, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        if y.size < deg + 1:
            return None, True
        try:
            p = np.polyfit(y, x, deg)
            return p, False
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
        
        keep_left = [lab for _, lab in left_cands[:int(self.cc_keep_top_per_side)]]
        keep_right = [lab for _, lab in right_cands[:int(self.cc_keep_top_per_side)]]
        keep = keep_left + keep_right
        
        if len(keep) == 0: return np.zeros_like(mask_u8)
        
        out = np.zeros_like(mask_u8)
        out[np.isin(labels, keep)] = 255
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

        fit0, _ = self.polyfit_with_rankcheck(y, x, 2)
        if fit0 is None: return False, None
        if abs(fit0[0]) > float(max_curve): return False, None

        pred0 = fit0[0]*y*y + fit0[1]*y + fit0[2]
        res = x - pred0
        inlier = np.abs(res) < float(self.inlier_residual_px)
        if int(np.sum(inlier)) < int(min_pts): return False, None

        y2 = y[inlier]
        x2 = x[inlier]
        y2_spread = float(np.max(y2) - np.min(y2))
        if y2_spread < float(min_y_spread): return False, None

        fit_quad, _ = self.polyfit_with_rankcheck(y2, x2, 2)
        fit_line, _ = self.polyfit_with_rankcheck(y2, x2, 1)

        if fit_quad is None or fit_line is None: 
            return False, None

        pred_quad = fit_quad[0]*y2*y2 + fit_quad[1]*y2 + fit_quad[2]
        pred_line = fit_line[0]*y2 + fit_line[1]

        err_quad = np.mean(np.abs(x2 - pred_quad))
        err_line = np.mean(np.abs(x2 - pred_line))

        if (err_line - err_quad) < 3.0:
            final_fit = np.array([0.0, fit_line[0], fit_line[1]], dtype=np.float64)
        else:
            final_fit = fit_quad

        if abs(final_fit[0]) > float(max_curve): return False, None
        return True, final_fit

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

    def _trackbar_map(self):
        w_t = self.win_tuning
        w1  = self.win_set_cam
        wl  = self.win_set_lidar
        wm  = self.win_motor
        return {
            "Track Bg (0:Blk, 1:Wht)":          w_t,
            "Center Offset (500=0)":             w_t,
            "Lane Color Min":   w_t, "Lane Color Max":   w_t,
            "Lane Vivid Min":   w_t, "Lane Vivid Max":   w_t,
            "Lane Light Min":   w_t, "Lane Light Max":   w_t,
            "Sliding Windows":  w_t, "Window Margin":    w_t,
            "Lane Width Init":  w_t,
            "Split Y (Near/Far)": w_t, "Max Fit Dist Y": w_t, "Cut Horizon Y": w_t,
            "Alpha Gain x1000": w_t, "Beta Gain x1000":  w_t,
            "Gamma Gain x1000": w_t, # ▼ [2차항(곡률) 기반 피드포워드 제어 추가]
            "Use Undistort": w1, "Cam Center X": w1, "Cam Center Y": w1,
            "FOV Omega": w1, "FOV Zoom": w1, "Center X Offset": w1,
            "View Top W": w1, "View Btm W": w1, "View Top Y": w1, "View Btm Y": w1,
            "Use Lidar": wl, "Lidar Zoom": wl, "Lidar Move X": wl, "Lidar Move Y": wl,
            "Warn Dist": wl, "Warn Width": wl, "Lidar Flip": wl,
            "Base Speed x100 (0=STOP)": wm, "Servo Gain x100": wm,
            "Curve Speed Drop %": wm, "Dead Zone x100": wm,
            "Servo Trim (100=center)": wm,
        }

    def save_trackbars(self, path="trackbar_settings.json"):
        data = {}
        for name, win in self._trackbar_map().items():
            try:
                data[name] = cv2.getTrackbarPos(name, win)
            except cv2.error:
                pass
        
        data["mode_offsets"] = self.mode_offsets

        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[INFO] 트랙바 전체 설정 저장 완료: {path}")

    def load_trackbars(self, path="trackbar_settings.json"):
        if not os.path.exists(path):
            print(f"[WARN] 설정 파일 없음: {path}")
            return
        with open(path, "r") as f:
            data = json.load(f)
        
        if "mode_offsets" in data:
            self.mode_offsets = {int(k): int(v) for k, v in data["mode_offsets"].items()}

        tb_map = self._trackbar_map()
        for name, val in data.items():
            if name in tb_map:
                try:
                    cv2.setTrackbarPos(name, tb_map[name], int(val))
                except cv2.error:
                    pass
        print(f"[INFO] 트랙바 설정 불러오기 완료: {path}")

    def status_callback(self, msg: Int32MultiArray):
        if msg.data and len(msg.data) >= 5:
            self.arduino_cur_v   = msg.data[0]
            self.arduino_cur_pos = msg.data[1]
            self.arduino_cur_pwm = msg.data[2]
            self.arduino_bat_j   = msg.data[3]
            self.arduino_bat_m   = msg.data[4]

    def publish_vehicle_cmd(self, target_v: int, servo_angle: int, dead_zone: int = None):
        now = time.time()
        if dead_zone is None:
            dead_zone = self.DEAD_ZONE

        if 0 < target_v < dead_zone:
            target_v = 0

        if self._prev_target_v == 0 and target_v > 0:
            self._kickstart_until = now + self.KICKSTART_DURATION

        actual_v = target_v
        if target_v > 0 and now < self._kickstart_until:
            actual_v = max(target_v, self.KICKSTART_SPEED)

        self._prev_target_v = target_v

        msg = Int32MultiArray()
        msg.data = [int(actual_v), int(np.clip(servo_angle, 0, 180))]
        self.pub_cmd.publish(msg)

    def auto_extract_white_lane_color(self, proc_view):
        hsv = cv2.cvtColor(proc_view, cv2.COLOR_BGR2HSV)
        h_img, w_img = hsv.shape[:2]

        roi_y_start = int(h_img * 0.6)
        roi = hsv[roi_y_start:h_img, :]
        v_channel = roi[:, :, 2]
        
        threshold_val = np.percentile(v_channel, 95)
        mask = v_channel >= threshold_val

        if np.sum(mask) > 50:
            target_h = int(np.median(roi[:, :, 0][mask]))
            target_s = int(np.median(roi[:, :, 1][mask]))
            target_v = int(np.median(roi[:, :, 2][mask]))

            h_min = 0
            h_max = 179
            s_min = 0
            s_max = min(60, target_s + 40)
            v_min = max(170, target_v - 40) 
            v_max = 255

            w_tuning = self.win_tuning
            cv2.setTrackbarPos("Track Bg (0:Blk, 1:Wht)", w_tuning, 0)
            cv2.setTrackbarPos("Lane Color Min", w_tuning, h_min)
            cv2.setTrackbarPos("Lane Color Max", w_tuning, h_max)
            cv2.setTrackbarPos("Lane Vivid Min", w_tuning, s_min)
            cv2.setTrackbarPos("Lane Vivid Max", w_tuning, s_max)
            cv2.setTrackbarPos("Lane Light Min", w_tuning, v_min)
            cv2.setTrackbarPos("Lane Light Max", w_tuning, v_max)
            
            self.auto_hsv_lower = np.array([h_min, s_min, v_min])
            self.auto_hsv_upper = np.array([h_max, s_max, v_max])
            self.is_color_calibrated = True

            path = "trackbar_settings.json"
            data = {}
            if os.path.exists(path):
                try:
                    with open(path, "r") as f:
                        data = json.load(f)
                except Exception:
                    pass

            data["Track Bg (0:Blk, 1:Wht)"] = 0
            data["Lane Color Min"] = h_min
            data["Lane Color Max"] = h_max
            data["Lane Vivid Min"] = s_min
            data["Lane Vivid Max"] = s_max
            data["Lane Light Min"] = v_min
            data["Lane Light Max"] = v_max

            with open(path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(f"[INFO] 🎯 흰색 차선 인식 완료! (색상값만 업데이트됨: V_min={v_min}, S_max={s_max})")
            return True
        return False

    def draw_bar(self, img, x, y, width, height, value, min_val, max_val, color, center_zero=False):
        cv2.rectangle(img, (x, y), (x + width, y + height), (50, 50, 50), -1) 
        if center_zero:
            mid_x = x + width // 2
            cv2.line(img, (mid_x, y), (mid_x, y + height), (255, 255, 255), 1)
            val_clamped = max(min_val, min(max_val, value))
            ratio = (val_clamped - min_val) / (max_val - min_val)
            bar_end_x = x + int(width * ratio)
            if value >= 0:
                cv2.rectangle(img, (mid_x, y), (bar_end_x, y + height), color, -1)
            else:
                cv2.rectangle(img, (bar_end_x, y), (mid_x, y + height), color, -1)
        else:
            val_clamped = max(min_val, min(max_val, value))
            ratio = (val_clamped - min_val) / (max_val - min_val)
            bar_width = int(width * ratio)
            cv2.rectangle(img, (x, y), (x + bar_width, y + height), color, -1)
        cv2.rectangle(img, (x, y), (x + width, y + height), (100, 100, 100), 1)

    def run_gui_loop(self):
        while self.is_running and rclpy.ok():
            raw_frame = None
            scan_data = None
            is_new_lidar = False
            
            with self.data_lock:
                if self.new_frame_available:
                    raw_frame = self.latest_decoded_frame
                    self.new_frame_available = False
                
                scan_data = self.latest_scan
                is_new_lidar = self.new_lidar_available
                self.new_lidar_available = False

            if self.show_ui:
                self.fetch_all_trackbars()
                
            if not self.ui_params: 
                cv2.waitKey(1)
                continue
            up = self.ui_params

            # =========================================================
            track_mode = self.system_driving_mode 

            if self.current_active_mode != track_mode:
                if self.current_active_mode != -1: 
                    saved_offset = self.mode_offsets.get(track_mode, 0)
                    try:
                        cv2.setTrackbarPos("Center Offset (500=0)", self.win_tuning, int(saved_offset + 500))
                        up["center_offset"] = saved_offset
                    except cv2.error:
                        pass
                self.current_active_mode = track_mode
            else:
                self.mode_offsets[track_mode] = up["center_offset"]

            internal_mode = track_mode
            self.internal_offset = float(up["center_offset"])

            if self.is_track_reversed:
                if track_mode == 1:
                    internal_mode = 2  
                    self.internal_offset = -self.internal_offset
                elif track_mode == 2:
                    internal_mode = 1  
                    self.internal_offset = -self.internal_offset

            if internal_mode == 2:
                self.global_lane_state = "RIGHT_LOCK"
            elif internal_mode == 1:
                self.global_lane_state = "LEFT_LOCK"
            elif internal_mode == 3:
                self.global_lane_state = "DIRECT"
            else:
                self.global_lane_state = "AUTO"
            # =========================================================

            # =========================================================
            # LiDAR 장애물 감지 로직 
            # =========================================================
            current_time = time.time()
            if current_time - self.last_lidar_time > 0.5:
                self.lidar_detected = False
                self.obstacle_side = "NONE"
                self.lidar_min_distance = 99.0

            if is_new_lidar and scan_data is not None and up["use_lidar"]:
                self.lidar_detected = False
                self.lidar_min_distance = 99.0
                self.obstacle_side = "NONE"
                
                lidar_img_size = 600
                self.lidar_canvas[:] = (0, 0, 0)
                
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
                
                x_points = r * np.cos(final_theta)
                y_points = r * np.sin(final_theta)

                u_all = (cx - y_points * lidar_scale).astype(np.int32)
                v_all = (cy - x_points * lidar_scale).astype(np.int32)

                in_roi  = (x_points > 0) & (x_points < roi_front) & (np.abs(y_points) < roi_side)
                out_roi = ~in_roi

                safe_mask = out_roi & (u_all >= 0) & (u_all < lidar_img_size) & (v_all >= 0) & (v_all < lidar_img_size)
                self.lidar_canvas[v_all[safe_mask], u_all[safe_mask]] = (0, 255, 0)

                danger_mask = in_roi & (u_all >= 0) & (u_all < lidar_img_size) & (v_all >= 0) & (v_all < lidar_img_size)
                self.lidar_canvas[v_all[danger_mask], u_all[danger_mask]] = (0, 0, 255)

                if np.any(in_roi):
                    self.lidar_detected = True
                    min_idx = np.argmin(x_points[in_roi])
                    nearest_x = x_points[in_roi][min_idx]
                    nearest_y = y_points[in_roi][min_idx]
                    self.lidar_min_distance = float(nearest_x)
                    if nearest_y > 0.05:   self.obstacle_side = "LEFT"
                    elif nearest_y < -0.05: self.obstacle_side = "RIGHT"
                    else:                   self.obstacle_side = "CENTER"

                box_x1 = cx - int(roi_side * lidar_scale)
                box_x2 = cx + int(roi_side * lidar_scale)
                box_y1 = cy - int(roi_front * lidar_scale)
                box_y2 = cy 
                
                box_color = (0, 0, 255) if self.lidar_detected else (255, 255, 0)
                if self.show_ui:
                    cv2.rectangle(self.lidar_canvas, (box_x1, box_y1), (box_x2, box_y2), box_color, 2)
                    
                    if self.lidar_detected:
                        dist_cm = self.lidar_min_distance * 100 
                        status_text = f"DIST: {dist_cm:.1f} cm"
                        cv2.putText(self.lidar_canvas, status_text, (cx - 100, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                        cv2.putText(self.lidar_canvas, f"SIDE: {self.obstacle_side}", (cx - 100, cy + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    else:
                        cv2.putText(self.lidar_canvas, "SAFE ZONE", (cx - 100, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    
                    cv2.circle(self.lidar_canvas, (cx, cy), 8, (255, 255, 255), -1)
                    cv2.circle(self.lidar_canvas, (cx, cy-15), 4, (0, 0, 255), -1) 

            # =========================================================
            # 추월 알고리즘 상태 머신
            # =========================================================
            if self.lidar_detected and self.lidar_min_distance < up["warn_dist"]:
                if self.avoidance_state == "NORMAL":
                    self.avoidance_state = "CHANGING_LANE"
                    self.avoidance_timer = current_time
                    if self.obstacle_side == "RIGHT" or self.obstacle_side == "CENTER":
                        self.target_offset_mm = -self.REAL_LANE_WIDTH_MM
                    else:
                        self.target_offset_mm = self.REAL_LANE_WIDTH_MM
            
            if self.avoidance_state == "CHANGING_LANE":
                if current_time - self.avoidance_timer > 3.0: 
                    self.avoidance_state = "LANE_STABILIZING"
                    self.avoidance_timer = current_time
                    self.target_offset_mm = 0.0
                    
            elif self.avoidance_state == "LANE_STABILIZING":
                if current_time - self.avoidance_timer > 1.5:
                    self.avoidance_state = "NORMAL"

            alpha_offset = 0.05
            self.current_offset_mm = (1.0 - alpha_offset) * self.current_offset_mm + alpha_offset * self.target_offset_mm

            # =========================================================
            if raw_frame is None:
                raw_k = cv2.waitKey(10)
                if raw_k != -1 and (raw_k & 0xFF) == 27:
                    self.is_running = False
                continue

            raw = raw_frame
            h, w = raw.shape[:2]

            if self.learned_lane_width_mm is None:
                self.learned_lane_width_mm = (up["lane_width_init_px"] * self.proc_scale) * self.proc_MM_PER_PX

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
                    self.M      = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
                    self.M_proc = cv2.getPerspectiveTransform(src_pts, self.dst_pts_proc)
                    self.Minv   = cv2.getPerspectiveTransform(self.dst_pts, src_pts)
                    self.prev_bev_params = (up["w_top"], up["w_btm"], up["y_top"], up["y_btm"], up["cx_offset"])
                except cv2.error: pass

            if self.M is not None and np.all(np.isfinite(self.M)):
                if self.show_ui:
                    final_view = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))
                proc_view  = cv2.warpPerspective(processed_raw, self.M_proc, (self.proc_w, self.proc_h))
            else:
                if self.show_ui:
                    final_view = processed_raw.copy()
                proc_view  = cv2.resize(processed_raw, (self.proc_w, self.proc_h))

            cut_y      = min(int(up["cut_y"]      * self.proc_scale), self.proc_h - 20)
            fit_limit_y = int(max(up["fit_limit_y"] * self.proc_scale, cut_y))
            fit_limit_y = min(fit_limit_y, self.proc_h - 15)
            split_y    = int(max(fit_limit_y + 5, min(up["split_y"] * self.proc_scale, self.proc_h - 5)))

            if cut_y > 0:
                cv2.rectangle(proc_view, (0, 0), (self.proc_w, cut_y), (0, 0, 0), -1)

            out_img = proc_view.copy() if self.show_ui else None

            if not self.is_color_calibrated:
                self.auto_extract_white_lane_color(proc_view)

            if self.clicked_point is not None:
                self.clicked_point = None 

            hsv = cv2.cvtColor(proc_view, cv2.COLOR_BGR2HSV)

            if up["track_bg"] == 1:
                v_threshold = up["hsv_lower"][2]
                lower_black  = np.array([0,   0,   0])
                upper_black  = np.array([179, 255, v_threshold])
                binary_mask  = cv2.inRange(hsv, lower_black, upper_black)
            else:
                white_mask = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])
                lower_black_floor = np.array([0, 0, 0])
                upper_black_floor = np.array([179, 255, 120])
                black_floor_mask = cv2.inRange(hsv, lower_black_floor, upper_black_floor)
                
                kernel_dilate = np.ones((7, 7), np.uint8)
                black_dilated = cv2.dilate(black_floor_mask, kernel_dilate, iterations=3)
                binary_mask = cv2.bitwise_and(white_mask, black_dilated)

            if self.show_ui:
                color_extracted = cv2.bitwise_and(proc_view, proc_view, mask=binary_mask)

            kernel = np.ones((3, 3), np.uint8) 
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
            
            binary_mask[:split_y, :] = 0
            
            binary_mask = self.filter_mask_by_connected_components(binary_mask, split_y, split_y)
            binary_warped = binary_mask // 255

            nonzero = binary_warped.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])
            base_margin = int(up["margin"] * self.proc_scale)
            minpix = 20

            status_near = "NONE"
            center_lane_inds = np.array([], dtype=np.int64)
            max_allowed_margin = max(base_margin, 100)

            # 공통 계산 (모든 모드에서 사용)
            user_offset_px      = self.internal_offset * self.proc_scale
            avoidance_offset_px = self.current_offset_mm * self.proc_PX_PER_MM
            total_offset_px     = user_offset_px + avoidance_offset_px

            fit_to_use_for_control = None
            control_target_x = self.proc_w / 2.0
            y0_near = y1_near = None

            # ---------------- 자동 차선 추종 로직 (Near Only) ----------------
            if internal_mode == 3: # DIRECT 모드
                center_fit_near = None
                center_lane_inds_list = []
                use_sliding_window = True
                
                if self.best_center_near is not None:
                    raw_prev_fit = np.copy(self.best_center_near)
                    raw_prev_fit[2] -= total_offset_px
                    
                    expected_x = self.eval_poly(raw_prev_fit, nonzeroy)
                    curve_factor = abs(raw_prev_fit[0])
                    dynamic_lock_margin = int(base_margin + (curve_factor * 20000.0))
                    lock_margin = min(dynamic_lock_margin, max_allowed_margin + 50) 
                    
                    good_inds = ((nonzerox >= expected_x - lock_margin) & 
                                 (nonzerox <= expected_x + lock_margin)).nonzero()[0]
                    
                    if len(good_inds) > minpix * 2: 
                        center_lane_inds = good_inds
                        use_sliding_window = False 
                        status_near = "DIRECT (TARGET LOCKED)"
                        
                        if self.show_ui:
                            num_shade_pts = int(self.proc_h - split_y)
                            if num_shade_pts > 2:
                                ploty_shade = np.linspace(split_y, self.proc_h - 1, num_shade_pts)
                                fitx_shade = self.eval_poly(raw_prev_fit, ploty_shade)
                                window_img = np.zeros_like(out_img)
                                left_line = np.array([np.transpose(np.vstack([fitx_shade - lock_margin, ploty_shade]))])
                                right_line = np.array([np.flipud(np.transpose(np.vstack([fitx_shade + lock_margin, ploty_shade])))])
                                pts = np.int32(np.hstack((left_line, right_line)))
                                cv2.fillPoly(window_img, [pts[0]], (0, 70, 0)) 
                                out_img = cv2.addWeighted(out_img, 1, window_img, 0.4, 0)

                if use_sliding_window:
                    status_near = "SEARCHING"
                    scan_start = int(self.proc_h * 0.4)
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
                        mid_x = self.proc_w / 2.0
                        best_x_base = min(filtered_peaks, key=lambda x: abs(x - mid_x))
                        
                        current_x = float(best_x_base)
                        nwindows = int(up["nwindows"])
                        window_height = int((self.proc_h - split_y) // max(1, nwindows))
                        dx = 0.0
                        prev_x = current_x
                        
                        for window in range(nwindows):
                            win_y_low = self.proc_h - (window + 1) * window_height
                            win_y_high = self.proc_h - window * window_height
                            
                            dynamic_margin = min(int(base_margin + abs(dx) * 1.0), max_allowed_margin)
                            win_x_low = int(current_x - dynamic_margin)
                            win_x_high = int(current_x + dynamic_margin)
                            
                            if self.show_ui:
                                cv2.rectangle(out_img, (win_x_low, win_y_low), (win_x_high, win_y_high), (0, 255, 255), 2)
                            
                            y_mask = (nonzeroy >= win_y_low) & (nonzeroy < win_y_high)
                            window_y_inds = y_mask.nonzero()[0]
                            window_x = nonzerox[window_y_inds]
                            good_inds = window_y_inds[(window_x >= win_x_low) & (window_x < win_x_high)]
                            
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
                
                if 'center_lane_inds' in locals() and len(center_lane_inds) > 0 and len(nonzerox) > 0:
                    valid_mask = center_lane_inds < len(nonzerox)
                    center_lane_inds = center_lane_inds[valid_mask]

                if len(center_lane_inds) > 0:
                    cx_pts = nonzerox[center_lane_inds]
                    cy_pts = nonzeroy[center_lane_inds]
                    if self.show_ui:
                        out_img[cy_pts, cx_pts] = [0, 255, 255] 
                    
                    mask_near = cy_pts >= split_y
                    valid_center_near, center_fit_near_raw = self.check_valid_lane(mask_near, cy_pts, cx_pts, min_pts=25, min_y_spread=20, max_curve=0.05)
                    
                    if valid_center_near:
                        center_fit_near = center_fit_near_raw
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    else:
                        status_near = "LOST"

                if center_fit_near is not None:
                    center_fit_near = center_fit_near.copy()
                    center_fit_near[2] += total_offset_px

                self.best_center_near, self.miss_center_near = self.gate_update_center(
                    self.best_center_near, center_fit_near, self.miss_center_near, status_near, self.prev_status_near)
                self.prev_status_near = status_near

                fit_to_use_for_control = self.best_center_near
                control_target_x = self.proc_w / 2.0

            else:
                # =========================================================
                # 모드 0, 1, 2 로직 (상태 기반 추종)
                # =========================================================
                if getattr(self, 'prev_internal_mode', -1) != internal_mode:
                    self.locked_lx = None
                    self.locked_rx = None
                    self.prev_internal_mode = internal_mode

                scan_start = int(self.proc_h * 0.4)
                histogram = np.sum(binary_warped[scan_start:, :], axis=0).astype(np.float32)
                midpoint = int(histogram.shape[0] // 2)

                hist_2d = histogram.reshape(1, -1)
                smoothed_hist = cv2.GaussianBlur(hist_2d, (31, 1), 0).flatten()
                hist_thresh = np.max(smoothed_hist) * 0.20
                
                peaks = []
                for i in range(1, len(smoothed_hist) - 1):
                    if smoothed_hist[i] > hist_thresh and smoothed_hist[i] >= smoothed_hist[i-1] and smoothed_hist[i] >= smoothed_hist[i+1]:
                        peaks.append(i)
                
                left_peaks = [p for p in peaks if p < midpoint]
                right_peaks = [p for p in peaks if p >= midpoint]

                if getattr(self, 'locked_lx', None) is None or not (0 <= self.locked_lx < self.proc_w):
                    leftx_base = max(left_peaks) if left_peaks else int(np.argmax(histogram[:midpoint]))
                else:
                    margin = 120
                    l_min = max(0, int(self.locked_lx - margin))
                    l_max = min(self.proc_w, int(self.locked_lx + margin))
                    if np.max(histogram[l_min:l_max]) > 0:
                        leftx_base = l_min + int(np.argmax(histogram[l_min:l_max]))
                    else:
                        self.locked_lx = None
                        leftx_base = max(left_peaks) if left_peaks else int(np.argmax(histogram[:midpoint]))

                if getattr(self, 'locked_rx', None) is None or not (0 <= self.locked_rx < self.proc_w):
                    rightx_base = min(right_peaks) if right_peaks else int(np.argmax(histogram[midpoint:]) + midpoint)
                else:
                    margin = 120
                    r_min = max(0, int(self.locked_rx - margin))
                    r_max = min(self.proc_w, int(self.locked_rx + margin))
                    if np.max(histogram[r_min:r_max]) > 0:
                        rightx_base = r_min + int(np.argmax(histogram[r_min:r_max]))
                    else:
                        self.locked_rx = None
                        rightx_base = min(right_peaks) if right_peaks else int(np.argmax(histogram[midpoint:]) + midpoint)

                nwindows = int(up["nwindows"])
                window_height = int((self.proc_h - split_y) // max(1, nwindows))

                leftx_current = float(leftx_base)
                rightx_current = float(rightx_base)
                min_safe_dist = 200
                left_lane_inds_list = []
                right_lane_inds_list = []
                left_dx = right_dx = 0.0
                prev_leftx = leftx_current
                prev_rightx = rightx_current

                for window in range(nwindows):
                    win_y_low = self.proc_h - (window + 1) * window_height
                    win_y_high = self.proc_h - window * window_height
                    
                    dynamic_margin_l = min(int(base_margin + abs(left_dx) * 1.0), max_allowed_margin)
                    dynamic_margin_r = min(int(base_margin + abs(right_dx) * 1.0), max_allowed_margin)
                    
                    win_xleft_low = int(leftx_current - dynamic_margin_l)
                    win_xleft_high = int(leftx_current + dynamic_margin_l)
                    win_xright_low = int(rightx_current - dynamic_margin_r)
                    win_xright_high = int(rightx_current + dynamic_margin_r)
                    current_mid = (leftx_current + rightx_current) / 2.0
                    win_xleft_high = min(win_xleft_high, int(current_mid - 20))
                    win_xright_low = max(win_xright_low, int(current_mid + 20))

                    if self.show_ui:
                        cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
                        cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)

                    y_mask = (nonzeroy >= win_y_low) & (nonzeroy < win_y_high)
                    window_y_inds = y_mask.nonzero()[0]
                    window_x = nonzerox[window_y_inds]
                    
                    good_left_inds = window_y_inds[(window_x >= win_xleft_low) & (window_x < win_xleft_high)]
                    good_right_inds = window_y_inds[(window_x >= win_xright_low) & (window_x < win_xright_high)]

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
                        rightx_current = leftx_current + self.learned_lane_width_mm * self.proc_PX_PER_MM
                    elif found_r and not found_l:
                        leftx_current = rightx_current - self.learned_lane_width_mm * self.proc_PX_PER_MM

                    leftx_current = float(np.clip(leftx_current, 0, self.proc_w - 1))
                    rightx_current = float(np.clip(rightx_current, 0, self.proc_w - 1))

                    if (rightx_current - leftx_current) < min_safe_dist:
                        mid = (leftx_current + rightx_current) / 2.0
                        leftx_current = float(np.clip(mid - min_safe_dist / 2.0, 0, self.proc_w - 1))
                        rightx_current = float(np.clip(mid + min_safe_dist / 2.0, 0, self.proc_w - 1))

                left_lane_inds = np.concatenate(left_lane_inds_list) if len(left_lane_inds_list) > 0 else np.array([], dtype=np.int64)
                right_lane_inds = np.concatenate(right_lane_inds_list) if len(right_lane_inds_list) > 0 else np.array([], dtype=np.int64)

                leftx = nonzerox[left_lane_inds] if len(left_lane_inds) > 0 else np.array([])
                lefty = nonzeroy[left_lane_inds] if len(left_lane_inds) > 0 else np.array([])
                rightx = nonzerox[right_lane_inds] if len(right_lane_inds) > 0 else np.array([])
                righty = nonzeroy[right_lane_inds] if len(right_lane_inds) > 0 else np.array([])

                mask_l_near = lefty >= split_y
                mask_r_near = righty >= split_y

                valid_l_near, l_fit_near = self.check_valid_lane(mask_l_near, lefty, leftx, min_pts=40, min_y_spread=30, max_curve=0.05)
                valid_r_near, r_fit_near = self.check_valid_lane(mask_r_near, righty, rightx, min_pts=40, min_y_spread=30, max_curve=0.05)

                if valid_l_near:
                    self.locked_lx = self.eval_poly(l_fit_near, self.proc_h - 1)
                else:
                    self.locked_lx = None

                if valid_r_near:
                    self.locked_rx = self.eval_poly(r_fit_near, self.proc_h - 1)
                else:
                    self.locked_rx = None

                if valid_l_near and valid_r_near:
                    y_mid = float((split_y + (self.proc_h - 1)) / 2.0)
                    l_x_mid = self.eval_poly(l_fit_near, y_mid)
                    r_x_mid = self.eval_poly(r_fit_near, y_mid)
                    detected_width_px = float(abs(r_x_mid - l_x_mid))
                    detected_width_mm = detected_width_px * self.proc_MM_PER_PX
                    if 300.0 < detected_width_mm < 600.0:
                        self.learned_lane_width_mm = 0.95 * self.learned_lane_width_mm + 0.05 * detected_width_mm

                if internal_mode == 1: 
                    if valid_l_near:
                        fit_to_use_for_control = l_fit_near
                        control_target_x = (self.proc_w / 2.0) + total_offset_px
                        status_near = "LEFT (State:L)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    elif valid_r_near: 
                        fit_to_use_for_control = r_fit_near
                        control_target_x = (self.proc_w / 2.0) + (self.learned_lane_width_mm * self.proc_PX_PER_MM) + total_offset_px
                        status_near = "RIGHT (Fallback)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    else:
                        status_near = "LOST"
                        
                elif internal_mode == 2: 
                    if valid_r_near:
                        fit_to_use_for_control = r_fit_near
                        control_target_x = (self.proc_w / 2.0) + total_offset_px
                        status_near = "RIGHT (State:R)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    elif valid_l_near: 
                        fit_to_use_for_control = l_fit_near
                        control_target_x = (self.proc_w / 2.0) - (self.learned_lane_width_mm * self.proc_PX_PER_MM) + total_offset_px
                        status_near = "LEFT (Fallback)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    else:
                        status_near = "LOST"
                        
                else: 
                    if valid_l_near and valid_r_near:
                        fit_to_use_for_control = (l_fit_near + r_fit_near) / 2.0
                        control_target_x = self.proc_w / 2.0 + total_offset_px
                        status_near = "AUTO (BOTH)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    elif valid_l_near:
                        fit_to_use_for_control = l_fit_near
                        control_target_x = (self.proc_w / 2.0) - (self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0) + total_offset_px
                        status_near = "AUTO (LEFT)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    elif valid_r_near:
                        fit_to_use_for_control = r_fit_near
                        control_target_x = (self.proc_w / 2.0) + (self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0) + total_offset_px
                        status_near = "AUTO (RIGHT)"
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    else:
                        status_near = "LOST"

                bg_center = None
                if valid_l_near and valid_r_near:
                    bg_center = (l_fit_near + r_fit_near) / 2.0
                elif valid_l_near:
                    d_px = self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0
                    bg_center, _, _ = self.stable_offset_refit(l_fit_near, split_y, self.proc_h - 1, d_px, sign=+1)
                elif valid_r_near:
                    d_px = self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0
                    bg_center, _, _ = self.stable_offset_refit(r_fit_near, split_y, self.proc_h - 1, d_px, sign=-1)

                self.best_center_near, self.miss_center_near = self.gate_update_center(
                    self.best_center_near, bg_center, self.miss_center_near, status_near, self.prev_status_near)
                self.prev_status_near = status_near

                if self.show_ui:
                    if len(left_lane_inds) > 0: out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [0, 0, 255]
                    if len(right_lane_inds) > 0: out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [255, 0, 0]

            # 화면에 현재 차량이 추종하고 있는 기준선 그리기
            if self.show_ui:
                ploty_near = np.linspace(split_y, self.proc_h - 1, max(2, int(self.proc_h - split_y)))
                if fit_to_use_for_control is not None and y0_near is not None and y1_near is not None:
                    py = ploty_near[(ploty_near >= y0_near) & (ploty_near <= y1_near)]
                    if py.size >= 2:
                        c_fitx_near = self.eval_poly(fit_to_use_for_control, py)
                        cv2.polylines(out_img, [np.int32(np.vstack([c_fitx_near, py]).T)], False, (0, 255, 255), 5)

                cv2.line(out_img, (0, split_y), (self.proc_w, split_y), (0, 255, 255), 2)
                cv2.putText(out_img, "NEAR LIMIT (Split Y)", (20, max(20, split_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                dt = time.time() - self.prev_time
                self.prev_time = time.time()
                self.fps = 0.9 * self.fps + 0.1 * (1 / dt if dt > 0 else 0)
                cv2.rectangle(out_img, (0, 0), (self.proc_w, 60), (20, 20, 20), -1)
                cv2.putText(out_img, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

            # ────────────── 조향각 계산 (Near Only PD 제어 + 피드포워드) ──────────────
            fit_to_use = fit_to_use_for_control 
            
            servo_angle       = 90
            C_err             = 0.0
            B_val             = 0.0
            curve_a_val       = 0.0 
            heading_error_deg = 0.0
            crosstrack_error_mm = 0.0
            tracking_status     = "LOST LANE"
            
            alpha_term = 0.0 
            beta_term = 0.0  
            gamma_term = 0.0 # ▼ [2차항(곡률) 힘 초기화]

            alpha_gain = up.get("alpha_gain", 0.1)
            beta_gain  = up.get("beta_gain",  0.5)
            gamma_gain = up.get("gamma_gain", 0.0) # 트랙바에서 불러오기
            servo_trim = up.get("servo_trim",  0)

            if fit_to_use is not None:
                curve_a_val = float(fit_to_use[0])
                B_val = float(fit_to_use[1])

                lane_x_at_vehicle = self.eval_poly(fit_to_use, float(self.proc_h - 1))
                
                C_err_px  = lane_x_at_vehicle - control_target_x
                C_err     = C_err_px * self.proc_MM_PER_PX   
                crosstrack_error_mm = C_err

                if abs(crosstrack_error_mm) < self.well_driving_tolerance_mm:
                    self.is_driving_well = True
                else:
                    self.is_driving_well = False

                heading_error_deg = float(np.degrees(np.arctan(B_val)))

                if abs(crosstrack_error_mm) <= 150.0:
                    tracking_status = "GOOD (Stable)"
                elif abs(crosstrack_error_mm) <= 300.0:
                    tracking_status = "WARNING (Slight drift)"
                else:
                    tracking_status = "POOR (Unstable)"

                alpha_term = C_err * alpha_gain
                beta_term = heading_error_deg * beta_gain
                
                # ▼ [2차항(곡률) 기반 피드포워드 수식] 
                # a값은 매우 작으므로 스케일을 20000.0배 키워서 트랙바 조작 직관성을 높였습니다.
                gamma_term = curve_a_val * gamma_gain * 20000.0

                # 최종 조향각에 오차(Alpha, Beta)와 곡률(Gamma)을 모두 반영
                raw_angle = 90.0 + servo_trim + alpha_term - beta_term - gamma_term

                max_angle_change = 5.0 
                angle_diff = raw_angle - self.prev_servo_angle
                angle_diff = np.clip(angle_diff, -max_angle_change, max_angle_change)
                
                smoothed_angle = self.prev_servo_angle + angle_diff
                self.prev_servo_angle = smoothed_angle
                
                servo_angle = int(np.clip(round(smoothed_angle), 0, 180))

            # ────────────── 아두이노 명령 발행 ──────────────
            base_speed = up.get("base_speed", 0)

            if self._start_mode:
                elapsed    = time.time() - self._ramp_start_t
                ramp_frac  = min(1.0, elapsed / max(self.RAMP_DURATION, 0.01))
                ramped_spd = int(self._ramp_start_spd +
                                 (self._ramp_target_spd - self._ramp_start_spd) * ramp_frac)
                if ramp_frac >= 1.0:
                    self._start_mode = False   
                effective_speed = ramped_spd
            elif self._driving:
                if self.avoidance_state != "NORMAL":
                    effective_speed = int(base_speed * up.get("curve_speed_drop", 0.6))
                else:
                    effective_speed = base_speed   
            else:
                effective_speed = 0            

            servo_active = self._driving or self._start_mode
            final_servo  = servo_angle if servo_active else (90 + up.get("servo_trim", 0))

            if self.lidar_detected and self.lidar_min_distance < 0.20:
                target_v = 0
                self._start_mode = False
                self._driving    = False
            elif effective_speed == 0:
                target_v = 0                    
            elif fit_to_use is None:
                target_v = 0                    
            else:
                target_v = effective_speed

            self.publish_vehicle_cmd(target_v, final_servo, dead_zone=up.get("dead_zone", self.DEAD_ZONE))

            # 🏁 RACE 모드 시 화면 그리기 및 통신 완전 생략
            if self.show_ui:
                # =========================================================
                # 텔레메트리 대시보드 그리기
                # =========================================================
                ui_w, ui_h = 600, 850   
                ui_img = self._ui_img
                ui_img[:] = (25, 25, 30) 

                header_color = (0, 100, 0)
                header_text = f"MODE: {self.global_lane_state} | [S]start [X]stop"
                if self.is_track_reversed:
                    header_text = f"MODE: {self.global_lane_state} (REVERSED!) | [S]go [X]stop"
                if self.avoidance_state != "NORMAL":
                    header_color = (0, 140, 255)
                    header_text = f"OVERTAKING: {self.avoidance_state} | Offset: {self.target_offset_mm}mm"
                elif self.lidar_detected:
                    header_color = (0, 0, 255)
                    header_text = f"OBSTACLE AHEAD! Side: {self.obstacle_side} | Dist: {self.lidar_min_distance*100:.1f}cm"
                elif self._start_mode:
                    header_color = (0, 180, 80)
                    elapsed  = time.time() - self._ramp_start_t
                    ramp_pct = min(100, int(elapsed / max(self.RAMP_DURATION, 0.01) * 100))
                    header_text = f"START MODE {ramp_pct}% | Target Spd: {target_v}"
                elif self._driving:
                    header_color = (0, 130, 60)
                    header_text = f"AUTONOMOUS DRIVING ({self.global_lane_state}) | Spd: {target_v}"

                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), header_color, -1)
                cv2.putText(ui_img, header_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

                LH  = 30   
                y   = 60   

                def txt(img, label, val, x, y, color=(200,200,200), font_scale=0.6):
                    cv2.putText(img, f"{label:<14s}{val}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)

                cv2.putText(ui_img, "1. CURRENT TUNING PARAMS", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,100), 2); y += LH
                txt(ui_img, "Alpha (Pull)  ", f"{alpha_gain:.3f}", 20, y, (200,200,255)); y += LH
                txt(ui_img, "Beta (Damp)   ", f"{beta_gain:.3f}", 20, y, (200,200,255)); y += LH
                txt(ui_img, "Gamma (Curve) ", f"{gamma_gain:.3f}", 20, y, (100,255,100)); y += LH # ▼ [추가된 트랙바 값 표시]
                txt(ui_img, "Servo Trim    ", f"{servo_trim:+d} deg", 20, y, (200,200,255)); y += LH + 10
                
                cv2.line(ui_img, (10, y), (ui_w-10, y), (70,70,70), 1); y += 20

                cv2.putText(ui_img, "2. VEHICLE ERROR METRICS", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,100), 2); y += LH
                
                txt(ui_img, "Cross Err (mm)", f"{crosstrack_error_mm:+6.1f}", 20, y, (0,255,255))
                self.draw_bar(ui_img, 240, y-15, 300, 20, crosstrack_error_mm, -500, 500, (0,255,255), center_zero=True)
                y += LH
                
                txt(ui_img, "Heading (deg) ", f"{heading_error_deg:+6.2f}", 20, y, (0,255,0))
                self.draw_bar(ui_img, 240, y-15, 300, 20, heading_error_deg, -45, 45, (0,255,0), center_zero=True)
                y += LH
                
                _cr = min(1.0, abs(curve_a_val) * 5000.0)
                color_a = (0, 255, 0) if _cr < 0.2 else (0, 165, 255) if _cr < 0.6 else (0, 0, 255)
                txt(ui_img, "Curve 'a' val ", f"{curve_a_val:+.6f}", 20, y, color_a)
                self.draw_bar(ui_img, 240, y-15, 300, 20, curve_a_val * 5000.0, -1, 1, color_a, center_zero=True)
                y += LH + 10

                cv2.line(ui_img, (10, y), (ui_w-10, y), (70,70,70), 1); y += 20

                cv2.putText(ui_img, "3. STEERING FORCE BALANCE", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,100), 2); y += LH
                
                txt(ui_img, "Alpha Force   ", f"{alpha_term:+6.1f} deg", 20, y, (255,100,100))
                self.draw_bar(ui_img, 240, y-15, 300, 20, alpha_term, -45, 45, (255,100,100), center_zero=True)
                y += LH
                
                txt(ui_img, "Beta Force    ", f"{-beta_term:+6.1f} deg", 20, y, (100,100,255))
                self.draw_bar(ui_img, 240, y-15, 300, 20, -beta_term, -45, 45, (100,100,255), center_zero=True)
                y += LH

                # ▼ [UI에 2차항(Gamma) 제어량 게이지 표시 추가]
                txt(ui_img, "Gamma Force   ", f"{gamma_term:+6.1f} deg", 20, y, (100,255,100))
                self.draw_bar(ui_img, 240, y-15, 300, 20, gamma_term, -45, 45, (100,255,100), center_zero=True)
                y += LH

                txt(ui_img, "FINAL SERVO   ", f"{servo_angle:3d} deg", 20, y, (255,255,0), font_scale=0.7)
                self.draw_bar(ui_img, 240, y-15, 300, 24, servo_angle - 90, -45, 45, (255,255,0), center_zero=True)
                y += LH + 10

                cv2.line(ui_img, (10, y), (ui_w-10, y), (70,70,70), 1); y += 20

                cv2.putText(ui_img, "4. SYSTEM STATUS", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,100), 2); y += LH
                
                tracking_color = (0,255,0)
                if "WARNING" in tracking_status: tracking_color = (0,255,255)
                elif "POOR" in tracking_status or "LOST" in tracking_status: tracking_color = (0,0,255)
                
                txt(ui_img, "Track Quality ", tracking_status, 20, y, tracking_color); y += LH
                
                well_driving_txt = "YES" if self.is_driving_well else "NO"
                txt(ui_img, "Driving Well? ", f"{well_driving_txt}", 20, y, (0,255,180)); y += LH

                txt(ui_img, "Target Lane   ", f"{status_near}", 20, y, (255,150,200)); y += LH
                txt(ui_img, "CMD Velocity  ", f"{target_v}", 20, y, (0,255,180)); y += LH
                
                bat_color = (0,255,0) if self.arduino_bat_m >= 600 else (0,0,255)
                txt(ui_img, "Motor Battery ", f"{self.arduino_bat_m:4d} mV", 20, y, bat_color)

                cv2.imshow(self.win_info, ui_img)
                cv2.imshow(self.win_lidar_radar, self.lidar_canvas)

                original_display = processed_raw.copy()
                src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
                cv2.polylines(original_display, [src_pts_int], True, (0, 255, 0), 2)

                out_display = cv2.resize(out_img, (self.output_w, self.output_h), interpolation=cv2.INTER_LINEAR)
                mask_display = cv2.resize(color_extracted, (640, 360), interpolation=cv2.INTER_LINEAR)

                cv2.imshow(self.win_original, original_display)
                cv2.imshow(self.win_dashboard, out_display)
                cv2.imshow(self.win_mask, mask_display)

            # 키 입력 처리 (백그라운드 동작)
            raw_k = cv2.waitKey(1)
            k = raw_k & 0xFF
            is_plain_key = (raw_k != -1) and (raw_k < 256)
            
            if k == 27 or (is_plain_key and k == ord('q')):
                self.is_running = False
            elif is_plain_key and (k == ord('r') or k == ord('R')):
                self.is_track_reversed = not self.is_track_reversed
                if self.is_track_reversed:
                    print("\n[INFO] 🔄 트랙 역방향(REVERSE) 모드 ON! (좌/우 차선 및 오프셋 반전 적용)")
                else:
                    print("\n[INFO] ➡️ 트랙 정방향(FORWARD) 모드 복귀!")
            elif is_plain_key and (k == ord('v') or k == ord('V')):
                self.show_ui = not self.show_ui
                if self.show_ui:
                    print("\n[INFO] 🛑 RACE 모드 해제: 텔레메트리 UI 출력 재개")
                else:
                    print("\n[INFO] 🏁 RACE 모드 활성화: UI 화면 출력 완전 OFF (차선 연산 집중 최고속도 모드)\n")
            elif is_plain_key and (k == ord('a') or k == ord('A')):
                self.is_color_calibrated = False
                print("[INFO] 🔄 흰색 차선 자동 인식 재시도")
            elif is_plain_key and (k == ord('s') or k == ord('S')):
                target_spd = up.get("base_speed", 0)
                dead_zone  = up.get("dead_zone", self.DEAD_ZONE)
                if target_spd > 0:
                    self._start_mode      = True
                    self._driving         = True
                    self._ramp_start_t    = time.time()
                    self._ramp_start_spd  = dead_zone + 100
                    self._ramp_target_spd = target_spd
                    print(f"[START] 스타트 모드 ON: {self._ramp_start_spd} → {target_spd} ({self.RAMP_DURATION}s)")
            elif is_plain_key and (k == ord('x') or k == ord('X')):
                self._start_mode  = False
                self._driving     = False
                self._ramp_target_spd = 0
                print("[STOP] 즉시 정지")
            elif is_plain_key and (k == ord('p') or k == ord('P')):
                self.save_trackbars()
            elif is_plain_key and (k == ord('l') or k == ord('L')):
                self.load_trackbars()

        try:
            cv2.destroyAllWindows()
        except:
            pass

    def shutdown(self):
        self.is_running = False

def main():
    rclpy.init()
    node = DriverDashboardHorizon()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        node.run_gui_loop()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"[ERROR] 예외 발생: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            stop_msg = Int32MultiArray()
            stop_msg.data = [0, 90]
            node.pub_cmd.publish(stop_msg)
            print("[INFO] 모터 정지 명령 발행")
        except Exception:
            pass
        node.shutdown()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()