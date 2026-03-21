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
        # 처리는 절반 해상도로, 표시만 원본 해상도
        self.proc_w = 640
        self.proc_h = 360
        self.proc_scale = self.proc_w / self.output_w   # 0.5
        # 처리 해상도 기준 px↔mm 스케일 (PX_PER_MM의 절반)
        self.proc_PX_PER_MM = self.PX_PER_MM * self.proc_scale
        self.proc_MM_PER_PX = 1.0 / self.proc_PX_PER_MM
        self.dst_pts = np.float32([[0, 0], [self.output_w, 0], [self.output_w, self.output_h], [0, self.output_h]])
        self.dst_pts_proc = np.float32([[0, 0], [self.proc_w, 0], [self.proc_w, self.proc_h], [0, self.proc_h]])

        self.latest_compressed_data = None
        self.new_frame_available = False

        self.M = np.eye(3, dtype=np.float32)
        self.M_proc = np.eye(3, dtype=np.float32)   # 처리용 행렬
        self.Minv = np.eye(3, dtype=np.float32)
        self.prev_bev_params = None

        self.fps = 0.0
        self.prev_time = time.time()

        # UI 이미지 재사용 (매 프레임 새로 할당 방지)
        self._ui_img   = np.zeros((520, 520, 3), dtype=np.uint8)

        self.best_center_near = None
        self.best_center_far = None
        self.alpha = 0.60
        self.learned_lane_width_mm = None          
        self.filtered_curve = 0.0
        self.filtered_steer_angle = 0.0

        self.miss_center_near = 0
        self.miss_center_far = 0
        self.center_miss_limit = 12          # 4 → 12: 12프레임까지 유지
        self.prev_status_near = "NONE"
        self.prev_status_far = "NONE"

        self.gate_da = 0.015
        self.gate_db = 4.0
        self.gate_dc = 200.0
        self.inlier_residual_px = 40.0       # 22 → 40: BEV 왜곡 여유 확대

        self.cc_min_area = 15                # 20 → 15: 작은 차선 조각도 허용
        self.cc_min_h = 4                    # 5 → 4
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

        # 킥스타트 상태 변수
        self.KICKSTART_SPEED    = 2000   # 정지마찰 극복용 순간 속도
        self.KICKSTART_DURATION = 0.15   # 킥스타트 지속 시간 (초)
        self.DEAD_ZONE          = 1200   # 이 값 이하는 모터가 안 돌아가는 영역
        self._kickstart_until   = 0.0    # 킥스타트 종료 시각
        self._prev_target_v     = 0      # 직전 프레임 target_v

        # ── 스타트 모드 상태 변수 ──
        # 'S' 키 → dead_zone+100 부터 base_speed 까지 RAMP_DURATION 초에 걸쳐 선형 증속
        # 'X' 키 → 즉시 정지
        self.RAMP_DURATION    = 2.0   # 증속 시간 (초)
        self._start_mode      = False  # 스타트 모드 활성 여부
        self._ramp_start_t    = 0.0   # 증속 시작 시각
        self._ramp_start_spd  = 0     # 증속 시작 속도
        self._ramp_target_spd = 0     # 증속 목표 속도
        self._driving         = False  # 램프 완료 후 주행 중 여부 (X 키로만 해제)

        # vehicle_cmd 발행: [target_v, servo_angle]
        self.pub_cmd = self.create_publisher(Int32MultiArray, 'vehicle_cmd', 10)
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
        self.win_motor = "Set 3: Motor Control"
        self.win_info = "Status & Steering Info"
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
        cv2.resizeWindow(self.win_info, 520, 760)
        cv2.namedWindow(self.win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_mask, 640, 360)
        cv2.namedWindow(self.win_lidar_radar, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_lidar_radar, 400, 400)

        self.clicked_point = None
        cv2.setMouseCallback(self.win_dashboard, self.mouse_callback_event)

        self.init_trackbars()
        self.load_trackbars()   # 시작 시 자동 불러오기
        self.ui_params = {}

    def mouse_callback_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def init_trackbars(self):
        w_tuning = self.win_tuning

        # ── [Lane Tuning Panel] 차선 인식 설정 ──
        cv2.createTrackbar("Track Bg (0:Blk, 1:Wht)", w_tuning, 0, 1, lambda x: None)
        cv2.createTrackbar("Track Mode (0:A,1:L,2:R,3:Direct)", w_tuning, 3, 3, lambda x: None)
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

        # ── 조향 게인 (교수님 수식: Angle = 90 ± C_mm*alpha ± heading_deg*beta) ──
        # alpha: C_err(mm 단위, 최대 ±675) 게인  → 트랙바/1000, 권장 0.010~0.050
        # beta:  heading_err(deg 단위, 최대 ±80) 게인 → 트랙바/1000, 권장 0.3~1.5
        cv2.createTrackbar("Alpha Gain x1000", w_tuning, 20, 2000, lambda x: None)
        cv2.createTrackbar("Beta Gain x1000",  w_tuning, 500, 2000, lambda x: None)

        # ── [Set 1: Camera & BEV] 카메라 설정 ──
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

        # ── [Set 2B: Lidar] 라이다 설정 ──
        w_lidar = self.win_set_lidar
        cv2.createTrackbar("Use Lidar", w_lidar, 1, 1, lambda x: None)
        cv2.createTrackbar("Lidar Zoom", w_lidar, 500, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move X", w_lidar, 480, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move Y", w_lidar, 500, 1000, lambda x: None)
        cv2.createTrackbar("Warn Dist", w_lidar, 50, 200, lambda x: None)
        cv2.createTrackbar("Warn Width", w_lidar, 20, 100, lambda x: None)
        cv2.createTrackbar("Lidar Flip", w_lidar, 1, 1, lambda x: None)

        # ── [Set 3: Motor Control] 모터·서보 제어 ──
        # Base Speed: 트랙바 1칸 = 100 단위 (0~50 → 실제 0~5000)
        w_motor = self.win_motor
        cv2.createTrackbar("Base Speed x100 (0=STOP)", w_motor, 0, 50, lambda x: None)
        cv2.createTrackbar("Servo Gain x100", w_motor, 100, 200, lambda x: None)
        cv2.createTrackbar("Curve Speed Drop %", w_motor, 60, 100, lambda x: None)
        # Dead Zone: 트랙바 1칸 = 100 단위 (0~30 → 실제 0~3000)
        cv2.createTrackbar("Dead Zone x100", w_motor, 12, 30, lambda x: None)
        # Servo Trim: 중립점 보정 (100 = 0, 범위 -20 ~ +20)
        cv2.createTrackbar("Servo Trim (100=center)", w_motor, 100, 120, lambda x: None)

    def fetch_all_trackbars(self):
        try:
            w_tuning = self.win_tuning
            w1       = self.win_set_cam
            w_lidar  = self.win_set_lidar
            w_motor  = self.win_motor
            self.ui_params = {
                # ── 라이다 ──
                "use_lidar":    cv2.getTrackbarPos("Use Lidar",    w_lidar) == 1,
                "lidar_zoom":   cv2.getTrackbarPos("Lidar Zoom",   w_lidar) / 100.0,
                "lidar_move_x": cv2.getTrackbarPos("Lidar Move X", w_lidar) - 500,
                "lidar_move_y": cv2.getTrackbarPos("Lidar Move Y", w_lidar) - 500,
                "warn_dist":    cv2.getTrackbarPos("Warn Dist",    w_lidar) / 100.0,
                "warn_width":   cv2.getTrackbarPos("Warn Width",   w_lidar) / 100.0,
                "lidar_flip":   cv2.getTrackbarPos("Lidar Flip",   w_lidar) == 1,

                # ── 카메라·BEV ──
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

                # ── 차선 인식 ──
                "track_bg":    cv2.getTrackbarPos("Track Bg (0:Blk, 1:Wht)",         w_tuning),
                "track_mode":  cv2.getTrackbarPos("Track Mode (0:A,1:L,2:R,3:Direct)",w_tuning),
                "center_offset":cv2.getTrackbarPos("Center Offset (500=0)",           w_tuning) - 500,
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

                # 조향 게인 (/ 1000.0 → 소수점 3자리)
                "alpha_gain": cv2.getTrackbarPos("Alpha Gain x1000", w_tuning) / 1000.0,
                "beta_gain":  cv2.getTrackbarPos("Beta Gain x1000",  w_tuning) / 1000.0,

                # ── 모터·서보 (트랙바 1칸 = 100 단위) ──
                "base_speed":       cv2.getTrackbarPos("Base Speed x100 (0=STOP)", w_motor) * 100,
                "servo_gain":       cv2.getTrackbarPos("Servo Gain x100",          w_motor) / 100.0,
                "curve_speed_drop": cv2.getTrackbarPos("Curve Speed Drop %",       w_motor) / 100.0,
                "dead_zone":        cv2.getTrackbarPos("Dead Zone x100",            w_motor) * 100,
                # 서보 트림: 100 기준, 실제 오프셋 = (값 - 100) 도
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
            import warnings
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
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

        # 1차 polyfit: 곡률 + inlier 필터용 (RankWarning 무시)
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

        # 2차 polyfit: RankWarning 나도 fit 값이 있으면 사용
        fit, _ = self.polyfit_with_rankcheck(y2, x2, 2)
        if fit is None: return False, None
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

    def _trackbar_map(self):
        """저장/불러오기 대상 트랙바 목록: {이름: 윈도우}"""
        w_t = self.win_tuning
        w1  = self.win_set_cam
        wl  = self.win_set_lidar
        wm  = self.win_motor
        return {
            # Lane Tuning
            "Track Bg (0:Blk, 1:Wht)":          w_t,
            "Track Mode (0:A,1:L,2:R,3:Direct)": w_t,
            "Center Offset (500=0)":              w_t,
            "Lane Color Min":   w_t, "Lane Color Max":   w_t,
            "Lane Vivid Min":   w_t, "Lane Vivid Max":   w_t,
            "Lane Light Min":   w_t, "Lane Light Max":   w_t,
            "Sliding Windows":  w_t, "Window Margin":    w_t,
            "Lane Width Init":  w_t,
            "Split Y (Near/Far)": w_t, "Max Fit Dist Y": w_t, "Cut Horizon Y": w_t,
            "Alpha Gain x1000": w_t, "Beta Gain x1000":  w_t,
            # Camera
            "Use Undistort": w1, "Cam Center X": w1, "Cam Center Y": w1,
            "FOV Omega": w1, "FOV Zoom": w1, "Center X Offset": w1,
            "View Top W": w1, "View Btm W": w1, "View Top Y": w1, "View Btm Y": w1,
            # Lidar
            "Use Lidar": wl, "Lidar Zoom": wl, "Lidar Move X": wl, "Lidar Move Y": wl,
            "Warn Dist": wl, "Warn Width": wl, "Lidar Flip": wl,
            # Motor
            "Base Speed x100 (0=STOP)": wm, "Servo Gain x100": wm,
            "Curve Speed Drop %": wm, "Dead Zone x100": wm,
            "Servo Trim (100=center)": wm,
        }

    def save_trackbars(self, path="trackbar_settings.json"):
        """현재 트랙바 값을 JSON 파일로 저장"""
        data = {}
        for name, win in self._trackbar_map().items():
            try:
                data[name] = cv2.getTrackbarPos(name, win)
            except cv2.error:
                pass
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[INFO] 트랙바 설정 저장 완료: {path}")

    def load_trackbars(self, path="trackbar_settings.json"):
        """JSON 파일에서 트랙바 값 불러오기"""
        if not os.path.exists(path):
            print(f"[WARN] 설정 파일 없음: {path}")
            return
        with open(path, "r") as f:
            data = json.load(f)
        tb_map = self._trackbar_map()
        for name, val in data.items():
            if name in tb_map:
                try:
                    cv2.setTrackbarPos(name, tb_map[name], int(val))
                except cv2.error:
                    pass
        print(f"[INFO] 트랙바 설정 불러오기 완료: {path}")

    def status_callback(self, msg: Int32MultiArray):
        """아두이노 vehicle_status 수신: [cur_v, cur_pos, cur_pwm, bat_j, bat_m]"""
        if msg.data and len(msg.data) >= 5:
            self.arduino_cur_v   = msg.data[0]
            self.arduino_cur_pos = msg.data[1]
            self.arduino_cur_pwm = msg.data[2]
            self.arduino_bat_j   = msg.data[3]
            self.arduino_bat_m   = msg.data[4]

    def publish_vehicle_cmd(self, target_v: int, servo_angle: int, dead_zone: int = None):
        """아두이노 vehicle_cmd 발행: [target_v, servo_angle]
        - 정지 → 주행 전환 시 킥스타트 적용
        - 데드존(dead_zone 이하) 속도는 0으로 처리
        """
        now = time.time()
        if dead_zone is None:
            dead_zone = self.DEAD_ZONE

        # 0이 아닌데 데드존 이하면 0으로 처리
        if 0 < target_v < dead_zone:
            target_v = 0

        # 정지 → 주행 전환 순간: 킥스타트 타이머 시작
        if self._prev_target_v == 0 and target_v > 0:
            self._kickstart_until = now + self.KICKSTART_DURATION

        # 킥스타트 구간이면 KICKSTART_SPEED 발행
        actual_v = target_v
        if target_v > 0 and now < self._kickstart_until:
            actual_v = max(target_v, self.KICKSTART_SPEED)

        self._prev_target_v = target_v

        msg = Int32MultiArray()
        msg.data = [int(actual_v), int(np.clip(servo_angle, 0, 180))]
        self.pub_cmd.publish(msg)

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
                
                x_points = r * np.cos(final_theta)
                y_points = r * np.sin(final_theta)

                # ── numpy 벡터화 (Python for loop 제거) ──
                u_all = (cx - y_points * lidar_scale).astype(np.int32)
                v_all = (cy - x_points * lidar_scale).astype(np.int32)

                in_roi  = (x_points > 0) & (x_points < roi_front) & (np.abs(y_points) < roi_side)
                out_roi = ~in_roi

                # 안전 포인트 (초록)
                safe_mask = out_roi & (u_all >= 0) & (u_all < lidar_img_size) & (v_all >= 0) & (v_all < lidar_img_size)
                lidar_canvas[v_all[safe_mask], u_all[safe_mask]] = (0, 255, 0)

                # 위험 포인트 (빨강)
                danger_mask = in_roi & (u_all >= 0) & (u_all < lidar_img_size) & (v_all >= 0) & (v_all < lidar_img_size)
                lidar_canvas[v_all[danger_mask], u_all[danger_mask]] = (0, 0, 255)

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
                raw_k = cv2.waitKey(10)
                if raw_k != -1 and (raw_k & 0xFF) == 27:
                    self.is_running = False
                continue

            np_arr = np.frombuffer(compressed_data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None:
                cv2.waitKey(1)
                continue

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
                # 표시용: 원본 해상도
                final_view = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))
                # 처리용: 절반 해상도 (차선 인식 연산 부하 ½ 감소)
                proc_view  = cv2.warpPerspective(processed_raw, self.M_proc, (self.proc_w, self.proc_h))
            else:
                final_view = processed_raw.copy()
                proc_view  = cv2.resize(processed_raw, (self.proc_w, self.proc_h))

            cut_y      = min(int(up["cut_y"]      * self.proc_scale), self.proc_h - 20)
            fit_limit_y = int(max(up["fit_limit_y"] * self.proc_scale, cut_y))
            fit_limit_y = min(fit_limit_y, self.proc_h - 15)
            split_y    = int(max(fit_limit_y + 5, min(up["split_y"] * self.proc_scale, self.proc_h - 5)))

            if cut_y > 0:
                cv2.rectangle(proc_view, (0, 0), (self.proc_w, cut_y), (0, 0, 0), -1)

            out_img = proc_view.copy()   # 처리·드로잉은 640×360

            if self.clicked_point is not None:
                cxx, cyy = self.clicked_point
                self.clicked_point = None
                # 클릭 좌표를 처리 해상도로 변환
                cxx_p = int(cxx * self.proc_scale)
                cyy_p = int(cyy * self.proc_scale)
                if 0 <= cxx_p < self.proc_w and 0 <= cyy_p < self.proc_h:
                    pixel_bgr = proc_view[cyy_p, cxx_p]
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

            # ── 색상 추출 (처리 해상도) ──
            hsv = cv2.cvtColor(proc_view, cv2.COLOR_BGR2HSV)

            if up["track_bg"] == 1:
                v_threshold = up["hsv_lower"][2]
                lower_black  = np.array([0,   0,   0])
                upper_black  = np.array([179, 255, v_threshold])
                mask_black   = cv2.inRange(hsv, lower_black, upper_black)
                lower_yellow = np.array([15, 50,  50])
                upper_yellow = np.array([35, 255, 255])
                mask_yellow  = cv2.inRange(hsv, lower_yellow, upper_yellow)
                binary_mask  = cv2.bitwise_or(mask_black, mask_yellow)
            else:
                binary_mask = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])

            color_extracted = cv2.bitwise_and(proc_view, proc_view, mask=binary_mask)

            kernel = np.ones((3, 3), np.uint8)          # (5,5) → (3,3): 얇은 차선 보존
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
            binary_mask[:fit_limit_y, :] = 0
            binary_mask = self.filter_mask_by_connected_components(binary_mask, fit_limit_y, split_y)
            binary_warped = binary_mask // 255

            nonzero = binary_warped.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])
            base_margin = int(up["margin"] * self.proc_scale)
            minpix = 20   # 해상도 절반이므로 minpix도 절반

            center_fit_near = None
            center_fit_far = None
            status_near = "NONE"
            status_far = "NONE"
            y0_near = y1_near = y0_far = y1_far = None
            center_lane_inds = np.array([], dtype=np.int64)  # 매 프레임 초기화

            max_allowed_margin = max(base_margin, 100)

            # ---------------- 자동 차선 추종 로직 ----------------
            if up["track_mode"] == 3:
                center_lane_inds_list = []
                use_sliding_window = True
                
                if self.best_center_near is not None:
                    raw_prev_fit = np.copy(self.best_center_near)
                    # 현재 오프셋 적용을 해제하고 원래 위치 기준으로 검색
                    raw_prev_fit[2] -= (float(up["center_offset"] * self.proc_scale) + (self.current_offset_mm * self.proc_PX_PER_MM))
                    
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
                        
                        num_shade_pts = int(self.proc_h - fit_limit_y)
                        if num_shade_pts > 2:
                            ploty_shade = np.linspace(fit_limit_y, self.proc_h - 1, num_shade_pts)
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
                        window_height = int((self.proc_h - fit_limit_y) // max(1, nwindows))
                        dx = 0.0
                        prev_x = current_x
                        
                        for window in range(nwindows):
                            win_y_low = self.proc_h - (window + 1) * window_height
                            win_y_high = self.proc_h - window * window_height
                            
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
                
                if 'center_lane_inds' in locals() and len(center_lane_inds) > 0 and len(nonzerox) > 0:
                    valid_mask = center_lane_inds < len(nonzerox)
                    center_lane_inds = center_lane_inds[valid_mask]

                if len(center_lane_inds) > 0:
                    cx_pts = nonzerox[center_lane_inds]
                    cy_pts = nonzeroy[center_lane_inds]
                    out_img[cy_pts, cx_pts] = [0, 255, 255] 
                    
                    mask_near = cy_pts >= split_y
                    mask_far = (cy_pts < split_y) & (cy_pts >= fit_limit_y)
                    
                    valid_center_near, center_fit_near_raw = self.check_valid_lane(mask_near, cy_pts, cx_pts, min_pts=25, min_y_spread=20, max_curve=0.25)
                    valid_center_far, center_fit_far_raw  = self.check_valid_lane(mask_far,  cy_pts, cx_pts, min_pts=30, min_y_spread=25, max_curve=0.25)
                    
                    if valid_center_near:
                        center_fit_near = center_fit_near_raw
                        y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                    else:
                        status_near = "LOST"
                    
                    if valid_center_far:
                        center_fit_far = center_fit_far_raw
                        y0_far, y1_far = float(fit_limit_y), float(split_y - 1)
                    else:
                        status_far = "LOST"

            else:
                scan_start = int(self.proc_h * 0.4)
                histogram = np.sum(binary_warped[scan_start:, :], axis=0)
                midpoint = int(histogram.shape[0] // 2)

                leftx_base = int(np.argmax(histogram[:midpoint]))
                rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

                nwindows = int(up["nwindows"])
                window_height = int((self.proc_h - fit_limit_y) // max(1, nwindows))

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
                    y_mid = float((split_y + (self.proc_h - 1)) / 2.0)
                    l_x_mid = self.eval_poly(l_fit_near, y_mid)
                    r_x_mid = self.eval_poly(r_fit_near, y_mid)
                    detected_width_px = float(abs(r_x_mid - l_x_mid))
                    detected_width_mm = detected_width_px * self.proc_MM_PER_PX
                    if 300.0 < detected_width_mm < 600.0:
                        self.learned_lane_width_mm = 0.95 * self.learned_lane_width_mm + 0.05 * detected_width_mm

                if valid_l_near and valid_r_near:
                    center_fit_near = (l_fit_near + r_fit_near) / 2.0
                    status_near = "BOTH"
                    y0_near, y1_near = float(split_y), float(self.proc_h - 1)
                elif valid_l_near:
                    y0 = float(np.min(lefty[mask_l_near]))
                    y1 = float(np.max(lefty[mask_l_near]))
                    d_px = self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0
                    center_fit_near, y0_near, y1_near = self.stable_offset_refit(l_fit_near, y0, y1, d_px, sign=+1)
                    status_near = "LEFT ONLY"
                elif valid_r_near:
                    y0 = float(np.min(righty[mask_r_near]))
                    y1 = float(np.max(righty[mask_r_near]))
                    d_px = self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0
                    center_fit_near, y0_near, y1_near = self.stable_offset_refit(r_fit_near, y0, y1, d_px, sign=-1)
                    status_near = "RIGHT ONLY"

                if valid_l_far and valid_r_far:
                    center_fit_far = (l_fit_far + r_fit_far) / 2.0
                    status_far = "BOTH"
                    y0_far, y1_far = float(fit_limit_y), float(split_y - 1)
                elif valid_l_far:
                    y0 = float(np.min(lefty[mask_l_far]))
                    y1 = float(np.max(lefty[mask_l_far]))
                    d_px = self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0
                    center_fit_far, y0_far, y1_far = self.stable_offset_refit(l_fit_far, y0, y1, d_px, sign=+1)
                    status_far = "LEFT ONLY"
                elif valid_r_far:
                    y0 = float(np.min(righty[mask_r_far]))
                    y1 = float(np.max(righty[mask_r_far]))
                    d_px = self.learned_lane_width_mm * self.proc_PX_PER_MM / 2.0
                    center_fit_far, y0_far, y1_far = self.stable_offset_refit(r_fit_far, y0, y1, d_px, sign=-1)
                    status_far = "RIGHT ONLY"

                if len(left_lane_inds) > 0: out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [0, 0, 255]
                if len(right_lane_inds) > 0: out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [255, 0, 0]

            # =========================================================
            # 공통 오프셋 적용 (UI 수동 입력 + LiDAR 회피 오프셋 결합)
            # ※ 원본 fit 배열에 직접 더하면 매 프레임 누적되므로 반드시 copy() 후 적용
            # =========================================================
            user_offset_px      = float(up["center_offset"]) * self.proc_scale
            avoidance_offset_px = self.current_offset_mm * self.proc_PX_PER_MM
            total_offset_px     = user_offset_px + avoidance_offset_px

            if center_fit_near is not None:
                center_fit_near = center_fit_near.copy()
                center_fit_near[2] += total_offset_px
            if center_fit_far is not None:
                center_fit_far = center_fit_far.copy()
                center_fit_far[2] += total_offset_px

            self.best_center_near, self.miss_center_near = self.gate_update_center(
                self.best_center_near, center_fit_near, self.miss_center_near, status_near, self.prev_status_near)
            self.best_center_far, self.miss_center_far = self.gate_update_center(
                self.best_center_far, center_fit_far, self.miss_center_far, status_far, self.prev_status_far)
            self.prev_status_near = status_near
            self.prev_status_far = status_far

            # ────────────── 그리기 ──────────────
            ploty_near = np.linspace(split_y, self.proc_h - 1, max(2, int(self.proc_h - split_y)))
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

            cv2.line(out_img, (0, fit_limit_y), (self.proc_w, fit_limit_y), (0, 0, 255), 2)
            cv2.putText(out_img, "MAX FIT LIMIT", (20, max(20, fit_limit_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.line(out_img, (0, split_y), (self.proc_w, split_y), (0, 255, 255), 2)
            cv2.putText(out_img, "SPLIT Y (Near / Far)", (20, max(20, split_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1 / dt if dt > 0 else 0)
            cv2.rectangle(out_img, (0, 0), (self.proc_w, 60), (20, 20, 20), -1)
            cv2.putText(out_img, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

            # ────────────── 조향각 계산 (교수님 수식) ──────────────
            # polyfit 결과: fit = [A, B, C]  (x = A*y² + B*y + C)
            #   A: 곡률항 (현재 무시)
            #   B: 헤딩 오차 (1차 기울기)
            #   C: 횡방향 오차 (상수항 - 이미지 중심 기준)
            # 수식: Angle = 90 + trim ± (C_err * alpha) ± (B * beta)
            fit_to_use = self.best_center_near if self.best_center_near is not None else self.best_center_far
            servo_angle       = 90
            C_err             = 0.0
            B_val             = 0.0
            heading_error_deg = 0.0
            crosstrack_error_mm = 0.0
            lane_side_status    = "UNKNOWN"
            tracking_status     = "LOST LANE"

            if fit_to_use is not None:
                # B, C 추출
                B_val = float(fit_to_use[1])

                # ── C_err: 차량 위치(이미지 하단) 기준 횡방향 오차 ──
                lane_x_at_vehicle = self.eval_poly(fit_to_use, float(self.proc_h - 1))
                C_err_px  = lane_x_at_vehicle - (self.proc_w / 2.0)
                C_err     = C_err_px * self.proc_MM_PER_PX   # mm 단위로 변환
                crosstrack_error_mm = C_err

                # ── B_val → 헤딩 각도(degree) 변환 ──
                # polyfit x = A*y² + B*y + C 에서 기울기 dx/dy = B (직선 구간, A≈0)
                # 실제 헤딩 오차 = arctan(B) in degrees
                heading_error_deg = float(np.degrees(np.arctan(B_val)))

                # 차선 위치 판단
                if lane_x_at_vehicle < self.proc_w / 2.0:
                    lane_side_status = "LEFT LANE"
                else:
                    lane_side_status = "RIGHT LANE"

                # 추종 품질 판단
                if abs(crosstrack_error_mm) <= 150.0:
                    tracking_status = "GOOD (Stable)"
                elif abs(crosstrack_error_mm) <= 300.0:
                    tracking_status = "WARNING (Slight drift)"
                else:
                    tracking_status = "POOR (Unstable)"

                # ── 교수님 수식 적용 (단위 통일, 적응형 게인) ──
                # Angle = 90 + trim + (C_mm * alpha) + (heading_deg * beta_adaptive)
                alpha_gain = up.get("alpha_gain", 0.1)
                beta_gain  = up.get("beta_gain",  0.5)
                servo_trim = up.get("servo_trim",  0)

                # 곡률(A항)로 직선/커브 판단 → beta 자동 조절
                # A가 크면(커브) beta를 최대, A가 0이면(직선) beta를 최소(20%)로 감쇄
                A_val       = abs(float(fit_to_use[0]))
                curve_ratio = min(1.0, A_val * 5000.0)   # 0(직선)~1(커브) 정규화
                beta_adaptive = beta_gain * (0.2 + 0.8 * curve_ratio)
                # 직선: beta × 0.2  →  커브: beta × 1.0

                # servo_gain: 조향 편차 전체를 스케일 (1.0 = 기본, 2.0 = 두 배 민감)
                servo_gain = up.get("servo_gain", 1.0)
                deviation  = (C_err * alpha_gain) + (heading_error_deg * beta_adaptive)
                raw_angle  = 90.0 + servo_trim + deviation * servo_gain
                servo_angle = int(np.clip(round(raw_angle), 0, 180))

            # ────────────── 아두이노로 명령 발행 ──────────────
            base_speed = up.get("base_speed", 0)

            # 스타트 모드: 선형 증속 계산
            if self._start_mode:
                elapsed    = time.time() - self._ramp_start_t
                ramp_frac  = min(1.0, elapsed / max(self.RAMP_DURATION, 0.01))
                ramped_spd = int(self._ramp_start_spd +
                                 (self._ramp_target_spd - self._ramp_start_spd) * ramp_frac)
                if ramp_frac >= 1.0:
                    self._start_mode = False   # 램프 완료, _driving은 유지
                effective_speed = ramped_spd
            elif self._driving:
                effective_speed = base_speed   # 램프 완료 후 고정 속도
            else:
                effective_speed = 0            # S 키 누르기 전 → 정지

            # ── 커브 속도 감소 적용 ──
            # curve_speed_drop: 최대 속도 감소 비율 (0.0=감소없음, 0.65=커브 정점에서 65% 감소)
            # effective_speed × (1 - curve_ratio × curve_speed_drop)
            if effective_speed > 0 and fit_to_use is not None:
                curve_speed_drop = up.get("curve_speed_drop", 0.0)
                _A_spd  = abs(float(fit_to_use[0]))
                _cr_spd = min(1.0, _A_spd * 5000.0)   # 0(직선)~1(커브)
                effective_speed = max(0, int(effective_speed * (1.0 - _cr_spd * curve_speed_drop)))

            # ── 서보 활성화 조건 ──
            servo_active = self._driving or self._start_mode
            final_servo  = servo_angle if servo_active else (90 + up.get("servo_trim", 0))

            if self.lidar_detected and self.lidar_min_distance < 0.25:
                target_v = 0
                self._start_mode = False
                self._driving    = False
            elif effective_speed == 0:
                target_v = 0                   # 대기 상태
            elif fit_to_use is None:
                target_v = 0                   # 차선 소실 시 정지
                # target_v = int(round(effective_speed * 0.4))  # 디버그: 강제 전진
            else:
                target_v = effective_speed

            self.publish_vehicle_cmd(target_v, final_servo,
                                     dead_zone=up.get("dead_zone", self.DEAD_ZONE))

            # ── ui_img 재사용 (매 프레임 새 할당 방지) ──
            ui_w, ui_h = 520, 760   # 높이 확장
            if self._ui_img.shape[0] != ui_h:
                self._ui_img = np.zeros((ui_h, ui_w, 3), dtype=np.uint8)
            ui_img = self._ui_img
            ui_img[:] = (30, 30, 30)

            # ── 상태바 ──
            if self.avoidance_state != "NORMAL":
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 140, 255), -1)
                cv2.putText(ui_img, f"DODGING: {self.avoidance_state}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            elif self.lidar_detected:
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 0, 255), -1)
                cv2.putText(ui_img, f"OBSTACLE! Side: {self.obstacle_side}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            elif self._start_mode:
                elapsed  = time.time() - self._ramp_start_t
                ramp_pct = min(100, int(elapsed / max(self.RAMP_DURATION, 0.01) * 100))
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 180, 80), -1)
                cv2.putText(ui_img, f"START MODE  {ramp_pct}%  spd:{target_v}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            elif self._driving:
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 130, 60), -1)
                cv2.putText(ui_img, f"DRIVING  spd:{target_v}  [X]stop [P]save [L]load", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)
            else:
                cv2.rectangle(ui_img, (0, 0), (ui_w, 40), (0, 100, 0), -1)
                cv2.putText(ui_img, "STANDBY  [S]start [X]stop [P]save [L]load", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)

            # ── 균일 간격 레이아웃 (LH = 줄 높이) ──
            LH  = 26   # 줄 높이(px)
            y   = 55   # 시작 y

            def txt(img, label, val, y, color=(200,200,200)):
                cv2.putText(img, f"{label:<14s}{val}", (15, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1)

            # ── 섹션 1: 차선 인식 상태 ──
            cv2.putText(ui_img, "[ Lane Detection ]", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1); y += LH
            bg_text = "WHITE(Black lines)" if up["track_bg"] == 1 else "BLACK(White lines)"
            mode_texts = ["Auto Both", "Left Only", "Right Only", "Auto Target"]
            txt(ui_img, "Color Filter", bg_text, y, (200,255,200)); y += LH
            txt(ui_img, "Track Mode  ", mode_texts[up['track_mode']], y, (0,255,255)); y += LH

            near_color = (0,255,0) if self.best_center_near is not None else (0,0,255)
            far_color  = (255,255,0) if self.best_center_far  is not None else (0,0,255)
            near_txt = f"OK ({status_near})" if self.best_center_near is not None else "LOST"
            far_txt  = f"OK ({status_far})"  if self.best_center_far  is not None else "LOST"
            txt(ui_img, "NEAR lane   ", near_txt, y, near_color); y += LH
            txt(ui_img, "FAR  lane   ", far_txt,  y, far_color);  y += LH
            lw_text = f"{self.learned_lane_width_mm:.1f} mm" if self.learned_lane_width_mm is not None else "---"
            txt(ui_img, "Lane Width  ", lw_text, y, (100,255,255)); y += LH + 4

            # ── 섹션 2: 조향 계산값 ──
            cv2.line(ui_img, (10, y), (ui_w-10, y), (70,70,70), 1); y += 10
            cv2.putText(ui_img, "[ Steering ]", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1); y += LH
            txt(ui_img, "Servo Angle ", f"{servo_angle:3d} deg", y, (0,255,255)); y += LH
            txt(ui_img, "Cross Err   ", f"{crosstrack_error_mm:+7.1f} mm", y, (0,220,255)); y += LH
            txt(ui_img, "Heading err ", f"{heading_error_deg:+.2f} deg", y, (180,255,180)); y += LH

            # 곡률 바
            try:
                _A  = abs(float(fit_to_use[0])) if fit_to_use is not None else 0.0
                _cr = min(1.0, _A * 5000.0)
                _beta_applied = up.get("beta_gain", 0.5) * (0.2 + 0.8 * _cr)
                bar = '|' * int(_cr * 16) + '.' * (16 - int(_cr * 16))
                txt(ui_img, "Curve       ", f"[{bar}] {_cr:.2f}", y, (255,200,100)); y += LH
                txt(ui_img, "Beta applied", f"{_beta_applied:.3f}  (x{0.2+0.8*_cr:.2f})", y, (255,200,100)); y += LH
            except Exception:
                y += LH * 2

            tracking_color = (0,255,0)
            if "WARNING" in tracking_status: tracking_color = (0,255,255)
            elif "POOR" in tracking_status or "LOST" in tracking_status: tracking_color = (0,0,255)
            txt(ui_img, "Tracking    ", tracking_status, y, tracking_color); y += LH
            txt(ui_img, "Detected    ", lane_side_status, y, (255,150,200)); y += LH + 4

            # ── 섹션 3: 게인 파라미터 ──
            cv2.line(ui_img, (10, y), (ui_w-10, y), (70,70,70), 1); y += 10
            cv2.putText(ui_img, "[ Gain Params ]", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1); y += LH
            alpha_gain = up.get("alpha_gain", 0.1)
            beta_gain  = up.get("beta_gain",  0.5)
            servo_trim = up.get("servo_trim",  0)
            txt(ui_img, "Alpha       ", f"{alpha_gain:.3f}", y, (200,200,255)); y += LH
            txt(ui_img, "Beta (base) ", f"{beta_gain:.3f}", y, (200,200,255)); y += LH
            txt(ui_img, "Servo Trim  ", f"{servo_trim:+d} deg", y, (200,200,255)); y += LH + 4

            # ── 섹션 4: 아두이노 텔레메트리 ──
            cv2.line(ui_img, (10, y), (ui_w-10, y), (70,70,70), 1); y += 10
            cv2.putText(ui_img, "[ Arduino Telemetry ]", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1); y += LH
            txt(ui_img, "CMD speed   ", f"{target_v:5d}  servo:{final_servo:3d}deg", y, (0,255,180)); y += LH
            txt(ui_img, "FB  speed   ", f"{self.arduino_cur_v:5d}  pwm:{self.arduino_cur_pwm:5d}", y, (180,255,100)); y += LH
            bat_j_color = (0,255,0) if self.arduino_bat_j >= 600 else (0,0,255)
            bat_m_color = (0,255,0) if self.arduino_bat_m >= 600 else (0,0,255)
            txt(ui_img, "BAT Jetson  ", f"{self.arduino_bat_j:4d}", y, bat_j_color); y += LH
            txt(ui_img, "BAT Motor   ", f"{self.arduino_bat_m:4d}", y, bat_m_color)

            cv2.imshow(self.win_info, ui_img)

            original_display = processed_raw.copy()
            src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
            cv2.polylines(original_display, [src_pts_int], True, (0, 255, 0), 2)

            # 처리 해상도(640×360) → 표시 해상도(1280×720) 업스케일
            out_display = cv2.resize(out_img, (self.output_w, self.output_h), interpolation=cv2.INTER_LINEAR)
            mask_display = cv2.resize(color_extracted, (640, 360), interpolation=cv2.INTER_LINEAR)

            cv2.imshow(self.win_original, original_display)
            cv2.imshow(self.win_dashboard, out_display)
            cv2.imshow(self.win_mask, mask_display)

            raw_k = cv2.waitKey(1)
            k = raw_k & 0xFF
            # 방향키 필터: Linux에서 방향키는 상위 바이트가 0xFF가 아님
            is_plain_key = (raw_k != -1) and (raw_k < 256)
            if k == 27 or (is_plain_key and k == ord('q')):
                self.is_running = False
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
    executor = MultiThreadedExecutor(num_threads=2)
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
        rclpy.shutdown()

if __name__ == "__main__":
    main()