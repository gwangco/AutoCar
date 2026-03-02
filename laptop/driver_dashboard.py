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
import warnings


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
            CompressedImage, 'image_raw/compressed', self.cam_callback,
            qos_profile, callback_group=self.cb_group
        )
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback,
            qos_profile, callback_group=self.cb_group
        )

        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(True)

        self.map_x = None
        self.map_y = None
        self.prev_fov_params = None

        self.output_w = 1280
        self.output_h = 720
        self.dst_pts = np.float32([
            [0, 0],
            [self.output_w, 0],
            [self.output_w, self.output_h],
            [0, self.output_h]
        ])

        self.latest_compressed_data = None
        self.new_frame_available = False

        self.M = None
        self.Minv = None
        self.prev_bev_params = None

        self.fps = 0.0
        self.prev_time = time.time()

        # Center tracking
        self.best_center_near = None
        self.best_center_far = None
        self.alpha = 0.85
        self.learned_lane_width = None

        # Gate/miss
        self.miss_center_near = 0
        self.miss_center_far = 0
        self.center_miss_limit = 8
        self.prev_status_near = "NONE"
        self.prev_status_far = "NONE"

        self.gate_da = 0.0008
        self.gate_db = 1.5
        self.gate_dc = 80.0

        self.inlier_residual_px = 25.0

        # ----- Connected Components(연결요소) 필터 파라미터 -----
        self.cc_min_area = 80
        self.cc_min_h = 18
        self.cc_max_w = 220
        self.cc_max_aspect = 1.10
        self.cc_keep_top_per_side = 12

        # ----- Lidar latest data -----
        self.latest_scan = None

        # Windows
        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_original = "Original View (BEV Guide)"
        self.win_set_cam = "Set 1: Camera & BEV"

        # ---- Set 2 split: Lane / Lidar ----
        self.win_set_lane = "Set 2A: Lane"
        self.win_set_lidar = "Set 2B: Lidar"

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)

        cv2.namedWindow(self.win_original, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_original, 640, 480)

        cv2.namedWindow(self.win_set_cam, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_cam, 450, 400)

        cv2.namedWindow(self.win_set_lane, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_lane, 450, 600)

        cv2.namedWindow(self.win_set_lidar, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_lidar, 450, 260)

        self.clicked_point = None
        cv2.setMouseCallback(self.win_dashboard, self.mouse_callback_event)

        self.init_trackbars()
        self.ui_params = {}

    def mouse_callback_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def init_trackbars(self):
        # ---- Set 1: Camera/BEV ----
        win1 = self.win_set_cam
        cv2.createTrackbar("Use Undistort", win1, 1, 1, lambda x: None)
        cv2.createTrackbar("Cam Center X", win1, 479, 640, lambda x: None)
        cv2.createTrackbar("Cam Center Y", win1, 269, 480, lambda x: None)
        cv2.createTrackbar("FOV Omega", win1, 870, 2000, lambda x: None)
        cv2.createTrackbar("FOV Zoom", win1, 727, 2000, lambda x: None)
        cv2.createTrackbar("Center X Offset", win1, 500, 1000, lambda x: None)
        cv2.createTrackbar("View Top W", win1, 364, 2000, lambda x: None)
        cv2.createTrackbar("View Btm W", win1, 1550, 4000, lambda x: None)
        cv2.createTrackbar("View Top Y", win1, 300, 540, lambda x: None)
        cv2.createTrackbar("View Btm Y", win1, 473, 540, lambda x: None)

        # ---- Set 2A: Lane ----
        win_lane = self.win_set_lane
        cv2.createTrackbar("Cut Horizon Y", win_lane, 0, 360, lambda x: None)
        cv2.createTrackbar("Max Fit Dist Y", win_lane, 250, 720, lambda x: None)
        cv2.createTrackbar("Split Y (Near/Far)", win_lane, 500, 720, lambda x: None)
        cv2.createTrackbar("Lane Width Init", win_lane, 600, 1200, lambda x: None)
        cv2.createTrackbar("Offset Eval Y", win_lane, 719, 719, lambda x: None)

        cv2.createTrackbar("Lane Color Min", win_lane, 5, 179, lambda x: None)
        cv2.createTrackbar("Lane Color Max", win_lane, 35, 179, lambda x: None)
        cv2.createTrackbar("Lane Vivid Min", win_lane, 52, 255, lambda x: None)
        cv2.createTrackbar("Lane Vivid Max", win_lane, 152, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Min", win_lane, 127, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Max", win_lane, 227, 255, lambda x: None)

        cv2.createTrackbar("Sliding Windows", win_lane, 12, 20, lambda x: None)
        cv2.createTrackbar("Window Margin", win_lane, 120, 300, lambda x: None)

        # ---- Set 2B: Lidar ----
        win_lidar = self.win_set_lidar
        cv2.createTrackbar("Use Lidar", win_lidar, 0, 1, lambda x: None)
        cv2.createTrackbar("Lidar Zoom", win_lidar, 500, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move X", win_lidar, 480, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move Y", win_lidar, 500, 1000, lambda x: None)
        cv2.createTrackbar("Warn Dist", win_lidar, 80, 200, lambda x: None)
        cv2.createTrackbar("Warn Width", win_lidar, 30, 100, lambda x: None)
        cv2.createTrackbar("Lidar Flip", win_lidar, 1, 1, lambda x: None)

    def fetch_all_trackbars(self):
        w1 = self.win_set_cam
        w_lane = self.win_set_lane
        w_lidar = self.win_set_lidar
        try:
            self.ui_params = {
                "use_lidar": cv2.getTrackbarPos("Use Lidar", w_lidar) == 1,
                "lidar_zoom": cv2.getTrackbarPos("Lidar Zoom", w_lidar) / 1000.0,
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

                "cut_y": cv2.getTrackbarPos("Cut Horizon Y", w_lane),
                "fit_limit_y": cv2.getTrackbarPos("Max Fit Dist Y", w_lane),
                "split_y": cv2.getTrackbarPos("Split Y (Near/Far)", w_lane),
                "lane_width_init": cv2.getTrackbarPos("Lane Width Init", w_lane),
                "offset_eval_y": cv2.getTrackbarPos("Offset Eval Y", w_lane),

                "hsv_lower": np.array([
                    cv2.getTrackbarPos("Lane Color Min", w_lane),
                    cv2.getTrackbarPos("Lane Vivid Min", w_lane),
                    cv2.getTrackbarPos("Lane Light Min", w_lane)
                ]),
                "hsv_upper": np.array([
                    cv2.getTrackbarPos("Lane Color Max", w_lane),
                    cv2.getTrackbarPos("Lane Vivid Max", w_lane),
                    cv2.getTrackbarPos("Lane Light Max", w_lane)
                ]),
                "nwindows": max(5, cv2.getTrackbarPos("Sliding Windows", w_lane)),
                "margin": max(40, cv2.getTrackbarPos("Window Margin", w_lane)),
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
        if not self.is_running:
            return
        with self.data_lock:
            self.latest_compressed_data = data.data
            self.new_frame_available = True

    def lidar_callback(self, msg: LaserScan):
        # 필요하면 이후 오버레이/경고 로직 추가
        with self.data_lock:
            self.latest_scan = msg

    def smooth_fit(self, current_fit, best_fit):
        if current_fit is None:
            return best_fit
        if best_fit is None:
            return current_fit
        return self.alpha * best_fit + (1.0 - self.alpha) * current_fit

    def polyfit_with_rankcheck(self, y, x, deg=2):
        y = np.asarray(y, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        if y.size < deg + 1:
            return None, True

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", np.RankWarning)
            p = np.polyfit(y, x, deg)
            warned = any(issubclass(wi.category, np.RankWarning) for wi in w)

        return p, warned

    def filter_mask_by_connected_components(self, mask_u8, fit_limit_y, split_y):
        if mask_u8 is None:
            return mask_u8

        h, w = mask_u8.shape[:2]
        if h == 0 or w == 0:
            return mask_u8

        if fit_limit_y > 0:
            mask_u8[:fit_limit_y, :] = 0

        bin01 = (mask_u8 > 0).astype(np.uint8)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(bin01, connectivity=8)
        if num <= 1:
            return mask_u8

        midx = w * 0.5
        left_cands = []
        right_cands = []

        for lab in range(1, num):
            x, y, ww, hh, area = stats[lab]
            if area < int(self.cc_min_area):
                continue
            if hh < int(self.cc_min_h):
                continue
            if ww > int(self.cc_max_w):
                continue

            aspect = float(ww) / float(hh + 1e-6)
            if aspect > float(self.cc_max_aspect):
                continue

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

        if len(keep) == 0:
            return np.zeros_like(mask_u8)

        out = np.zeros_like(mask_u8)
        for lab in keep:
            out[labels == lab] = 255
        return out

    def check_valid_lane(self, mask, y_pts, x_pts,
                         min_pts=80, min_y_spread=60, max_curve=0.01,
                         max_y_gap=None):
        if np.sum(mask) < int(min_pts):
            return False, None

        y = y_pts[mask].astype(np.float32)
        x = x_pts[mask].astype(np.float32)
        if y.size < int(min_pts):
            return False, None

        y_spread = float(np.max(y) - np.min(y))
        if y_spread < float(min_y_spread):
            return False, None

        order = np.argsort(y)
        y = y[order]
        x = x[order]

        if max_y_gap is not None and y.size >= int(min_pts):
            gaps = np.diff(y)
            if gaps.size > 0:
                max_gap = float(np.max(gaps))
                if (max_gap > float(max_y_gap)) and (max_gap > 0.35 * y_spread):
                    cut = int(np.argmax(gaps) + 1)
                    y1, x1 = y[:cut], x[:cut]
                    y2, x2 = y[cut:], x[cut:]
                    if y2.size > y1.size:
                        y, x = y2, x2
                    else:
                        y, x = y1, x1

                    if y.size < int(min_pts):
                        return False, None
                    y_spread = float(np.max(y) - np.min(y))
                    if y_spread < float(min_y_spread):
                        return False, None

        fit0, warned0 = self.polyfit_with_rankcheck(y, x, 2)
        if fit0 is None or warned0:
            return False, None

        if abs(fit0[0]) > float(max_curve):
            return False, None

        pred0 = fit0[0]*y*y + fit0[1]*y + fit0[2]
        res = x - pred0
        inlier = np.abs(res) < float(self.inlier_residual_px)

        if int(np.sum(inlier)) < int(min_pts):
            return False, None

        y2 = y[inlier]
        x2 = x[inlier]
        y2_spread = float(np.max(y2) - np.min(y2))
        if y2_spread < float(min_y_spread):
            return False, None

        fit, warned1 = self.polyfit_with_rankcheck(y2, x2, 2)
        if fit is None or warned1:
            return False, None

        if abs(fit[0]) > float(max_curve):
            return False, None

        return True, fit

    def eval_poly(self, fit, y):
        return fit[0]*y*y + fit[1]*y + fit[2]

    def normal_offset_refit(self, base_fit, y0, y1, d, sign, n=80):
        if base_fit is None:
            return None, None, None

        y0 = float(y0)
        y1 = float(y1)
        if y1 <= y0 + 2:
            return None, None, None

        ys = np.linspace(y0, y1, int(max(30, n))).astype(np.float32)
        xs = (base_fit[0]*ys*ys + base_fit[1]*ys + base_fit[2]).astype(np.float32)

        m = (2.0*base_fit[0]*ys + base_fit[1]).astype(np.float32)  # dx/dy
        denom = np.sqrt(1.0 + m*m).astype(np.float32) + 1e-6

        nx = 1.0 / denom
        ny = -m / denom

        s = float(sign)
        dd = float(d)

        x_off = xs + s * dd * nx
        y_off = ys + s * dd * ny

        ok = (y_off >= 0.0) & (y_off <= float(self.output_h - 1))
        if int(np.sum(ok)) < 12:
            return None, None, None

        y_use = y_off[ok].astype(np.float32)
        x_use = x_off[ok].astype(np.float32)

        order = np.argsort(y_use)
        y_use = y_use[order]
        x_use = x_use[order]
        dy = np.diff(y_use, prepend=y_use[0])
        keep = np.abs(dy) > 0.5
        y_use = y_use[keep]
        x_use = x_use[keep]

        if y_use.size < 12:
            return None, None, None
        if float(np.max(y_use) - np.min(y_use)) < 20.0:
            return None, None, None

        fit, warned = self.polyfit_with_rankcheck(y_use, x_use, 2)
        if fit is None or warned:
            return None, None, None

        return fit, float(np.min(y_use)), float(np.max(y_use))

    def gate_update_center(self, best_fit, new_fit, miss_count, status_now, status_prev):
        if new_fit is None:
            miss_count += 1
            if miss_count >= self.center_miss_limit:
                return None, miss_count
            return best_fit, miss_count

        if best_fit is None or status_now != status_prev:
            return new_fit, 0

        da = abs(new_fit[0] - best_fit[0])
        db = abs(new_fit[1] - best_fit[1])
        dc = abs(new_fit[2] - best_fit[2])

        if (da > self.gate_da) or (db > self.gate_db) or (dc > self.gate_dc):
            miss_count += 1
            if miss_count >= self.center_miss_limit:
                return None, miss_count
            return best_fit, miss_count

        return self.smooth_fit(new_fit, best_fit), 0

    def run_gui_loop(self):
        while self.is_running and rclpy.ok():
            compressed_data = None
            with self.data_lock:
                if self.new_frame_available:
                    compressed_data = self.latest_compressed_data
                    self.new_frame_available = False

            if compressed_data is None:
                k = cv2.waitKey(1) & 0xFF
                if k == 27 or k == ord('q'):
                    self.is_running = False
                continue

            np_arr = np.frombuffer(compressed_data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None:
                continue

            h, w = raw.shape[:2]

            self.fetch_all_trackbars()
            if not self.ui_params:
                continue
            up = self.ui_params

            if self.learned_lane_width is None:
                self.learned_lane_width = float(up["lane_width_init"])

            # ---- undistort ----
            fov_params = (w, h, up["cx_cam"], up["cy_cam"], up["omega"], up["zoom"])
            if up["use_undistort"]:
                if self.prev_fov_params != fov_params:
                    self.map_x, self.map_y = self.generate_fov_map(*fov_params)
                    self.prev_fov_params = fov_params
                processed_raw = cv2.remap(raw, self.map_x, self.map_y, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT)
            else:
                processed_raw = raw

            # ---- BEV ----
            cx_bev = w // 2
            shifted_cx = cx_bev + up["cx_offset"]

            bev_params = (up["w_top"], up["w_btm"], up["y_top"], up["y_btm"], shifted_cx)
            src_pts = np.float32([
                [shifted_cx - up["w_top"], up["y_top"]],
                [shifted_cx + up["w_top"], up["y_top"]],
                [shifted_cx + up["w_btm"], up["y_btm"]],
                [shifted_cx - up["w_btm"], up["y_btm"]],
            ])

            if bev_params != self.prev_bev_params:
                self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
                self.Minv = cv2.getPerspectiveTransform(self.dst_pts, src_pts)
                self.prev_bev_params = bev_params

            final_view = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))

            cut_y = int(up["cut_y"])
            if cut_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, cut_y), (0, 0, 0), -1)

            out_img = final_view.copy()

            # ---- Click auto-pick HSV ----
            if self.clicked_point is not None:
                cx, cy = self.clicked_point
                self.clicked_point = None
                if 0 <= cx < self.output_w and 0 <= cy < self.output_h:
                    pixel_bgr = final_view[cy, cx]
                    pixel_hsv = cv2.cvtColor(np.uint8([[pixel_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
                    p_h, p_s, p_v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                    margin_h, margin_s, margin_v = 15, 50, 50
                    w_lane = self.win_set_lane
                    cv2.setTrackbarPos("Lane Color Min", w_lane, max(0, p_h - margin_h))
                    cv2.setTrackbarPos("Lane Color Max", w_lane, min(179, p_h + margin_h))
                    cv2.setTrackbarPos("Lane Vivid Min", w_lane, max(0, p_s - margin_s))
                    cv2.setTrackbarPos("Lane Vivid Max", w_lane, min(255, p_s + margin_s))
                    cv2.setTrackbarPos("Lane Light Min", w_lane, max(0, p_v - margin_v))
                    cv2.setTrackbarPos("Lane Light Max", w_lane, min(255, p_v + margin_v))

            fit_limit_y = int(max(up["fit_limit_y"], cut_y))
            split_y = int(max(fit_limit_y + 80, min(up["split_y"], self.output_h - 50)))
            offset_eval_y = int(np.clip(up["offset_eval_y"], split_y, self.output_h - 1))

            # ---- Binary ----
            hsv = cv2.cvtColor(final_view, cv2.COLOR_BGR2HSV)
            binary_mask = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])

            kernel = np.ones((5, 5), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

            binary_mask[:fit_limit_y, :] = 0

            # ---- CC filter (big blob 제거) ----
            binary_mask = self.filter_mask_by_connected_components(binary_mask, fit_limit_y, split_y)
            binary_warped = binary_mask // 255

            # ---- Histogram base ----
            histogram = np.sum(binary_warped[int(self.output_h * 2 / 3):, :], axis=0)
            midpoint = int(histogram.shape[0] // 2)
            leftx_base = int(np.argmax(histogram[:midpoint]))
            rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

            # ---- Sliding windows ----
            nwindows = int(up["nwindows"])
            window_height = int((self.output_h - fit_limit_y) // max(1, nwindows))

            nonzero = binary_warped.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])

            leftx_current = float(leftx_base)
            rightx_current = float(rightx_base)

            base_margin = int(up["margin"])
            minpix = 40
            min_safe_dist = 200

            left_lane_inds = []
            right_lane_inds = []

            left_dx, right_dx = 0.0, 0.0
            prev_leftx, prev_rightx = leftx_current, rightx_current

            for window in range(nwindows):
                win_y_low = self.output_h - (window + 1) * window_height
                win_y_high = self.output_h - window * window_height

                dynamic_margin_l = int(base_margin + abs(left_dx) * 1.5)
                dynamic_margin_r = int(base_margin + abs(right_dx) * 1.5)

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

                left_lane_inds.append(good_left_inds)
                right_lane_inds.append(good_right_inds)

                found_l = len(good_left_inds) > minpix
                found_r = len(good_right_inds) > minpix

                if found_l and found_r:
                    new_lx = float(np.mean(nonzerox[good_left_inds]))
                    new_rx = float(np.mean(nonzerox[good_right_inds]))
                    if new_rx - new_lx > min_safe_dist:
                        left_dx = new_lx - prev_leftx
                        right_dx = new_rx - prev_rightx
                        leftx_current = new_lx
                        rightx_current = new_rx
                        prev_leftx = new_lx
                        prev_rightx = new_rx
                    else:
                        left_dx *= 0.2
                        right_dx *= 0.2
                        leftx_current += left_dx
                        rightx_current += right_dx

                elif found_l and (not found_r):
                    new_lx = float(np.mean(nonzerox[good_left_inds]))
                    left_dx = new_lx - prev_leftx
                    leftx_current = new_lx
                    prev_leftx = new_lx

                    rightx_current = leftx_current + float(self.learned_lane_width)
                    right_dx = left_dx
                    prev_rightx = rightx_current

                elif found_r and (not found_l):
                    new_rx = float(np.mean(nonzerox[good_right_inds]))
                    right_dx = new_rx - prev_rightx
                    rightx_current = new_rx
                    prev_rightx = new_rx

                    leftx_current = rightx_current - float(self.learned_lane_width)
                    left_dx = right_dx
                    prev_leftx = leftx_current

                else:
                    left_dx *= 0.2
                    right_dx *= 0.2
                    leftx_current += left_dx
                    rightx_current += right_dx

                leftx_current = float(np.clip(leftx_current, 0, self.output_w - 1))
                rightx_current = float(np.clip(rightx_current, 0, self.output_w - 1))

                if (rightx_current - leftx_current) < min_safe_dist:
                    mid = (leftx_current + rightx_current) / 2.0
                    leftx_current = float(np.clip(mid - min_safe_dist / 2.0, 0, self.output_w - 1))
                    rightx_current = float(np.clip(mid + min_safe_dist / 2.0, 0, self.output_w - 1))

            left_lane_inds = np.concatenate(left_lane_inds) if len(left_lane_inds) > 0 else np.array([], dtype=np.int64)
            right_lane_inds = np.concatenate(right_lane_inds) if len(right_lane_inds) > 0 else np.array([], dtype=np.int64)

            leftx = nonzerox[left_lane_inds] if left_lane_inds.size > 0 else np.array([])
            lefty = nonzeroy[left_lane_inds] if left_lane_inds.size > 0 else np.array([])
            rightx = nonzerox[right_lane_inds] if right_lane_inds.size > 0 else np.array([])
            righty = nonzeroy[right_lane_inds] if right_lane_inds.size > 0 else np.array([])

            mask_l_near = lefty >= split_y
            mask_r_near = righty >= split_y
            mask_l_far = (lefty < split_y) & (lefty >= fit_limit_y)
            mask_r_far = (righty < split_y) & (righty >= fit_limit_y)

            valid_l_near, l_fit_near = self.check_valid_lane(
                mask_l_near, lefty, leftx, min_pts=80, min_y_spread=60, max_curve=0.01,
                max_y_gap=None
            )
            valid_r_near, r_fit_near = self.check_valid_lane(
                mask_r_near, righty, rightx, min_pts=80, min_y_spread=60, max_curve=0.01,
                max_y_gap=None
            )

            valid_l_far, l_fit_far = self.check_valid_lane(
                mask_l_far, lefty, leftx, min_pts=90, min_y_spread=80, max_curve=0.02,
                max_y_gap=35.0
            )
            valid_r_far, r_fit_far = self.check_valid_lane(
                mask_r_far, righty, rightx, min_pts=90, min_y_spread=80, max_curve=0.02,
                max_y_gap=35.0
            )

            if valid_l_near and valid_r_near:
                y_mid = float((split_y + (self.output_h - 1)) / 2.0)
                l_x_mid = self.eval_poly(l_fit_near, y_mid)
                r_x_mid = self.eval_poly(r_fit_near, y_mid)
                detected_width = float(abs(r_x_mid - l_x_mid))
                if 200.0 < detected_width < 1000.0:
                    self.learned_lane_width = 0.95 * float(self.learned_lane_width) + 0.05 * detected_width

            center_fit_near = None
            status_near = "NONE"
            y0_near = y1_near = None

            if valid_l_near and valid_r_near:
                center_fit_near = (l_fit_near + r_fit_near) / 2.0
                status_near = "BOTH"
                y0_near, y1_near = float(split_y), float(self.output_h - 1)
            elif valid_l_near:
                y0 = float(np.min(lefty[mask_l_near]))
                y1 = float(np.max(lefty[mask_l_near]))
                d = float(self.learned_lane_width) / 2.0
                center_fit_near, y0_near, y1_near = self.normal_offset_refit(l_fit_near, y0, y1, d, sign=+1, n=90)
                status_near = "LEFT ONLY"
            elif valid_r_near:
                y0 = float(np.min(righty[mask_r_near]))
                y1 = float(np.max(righty[mask_r_near]))
                d = float(self.learned_lane_width) / 2.0
                center_fit_near, y0_near, y1_near = self.normal_offset_refit(r_fit_near, y0, y1, d, sign=-1, n=90)
                status_near = "RIGHT ONLY"

            center_fit_far = None
            status_far = "NONE"
            y0_far = y1_far = None

            if valid_l_far and valid_r_far:
                center_fit_far = (l_fit_far + r_fit_far) / 2.0
                status_far = "BOTH"
                y0_far, y1_far = float(fit_limit_y), float(split_y - 1)
            elif valid_l_far:
                y0 = float(np.min(lefty[mask_l_far]))
                y1 = float(np.max(lefty[mask_l_far]))
                d = float(self.learned_lane_width) / 2.0
                center_fit_far, y0_far, y1_far = self.normal_offset_refit(l_fit_far, y0, y1, d, sign=+1, n=80)
                status_far = "LEFT ONLY"
            elif valid_r_far:
                y0 = float(np.min(righty[mask_r_far]))
                y1 = float(np.max(righty[mask_r_far]))
                d = float(self.learned_lane_width) / 2.0
                center_fit_far, y0_far, y1_far = self.normal_offset_refit(r_fit_far, y0, y1, d, sign=-1, n=80)
                status_far = "RIGHT ONLY"

            self.best_center_near, self.miss_center_near = self.gate_update_center(
                self.best_center_near, center_fit_near, self.miss_center_near, status_near, self.prev_status_near
            )
            self.best_center_far, self.miss_center_far = self.gate_update_center(
                self.best_center_far, center_fit_far, self.miss_center_far, status_far, self.prev_status_far
            )
            self.prev_status_near = status_near
            self.prev_status_far = status_far

            ploty_near = np.linspace(split_y, self.output_h - 1, max(2, int(self.output_h - split_y)))
            ploty_far = np.linspace(fit_limit_y, split_y - 1, max(2, int(split_y - fit_limit_y)))

            if valid_l_near:
                l_fitx_near = l_fit_near[0]*ploty_near**2 + l_fit_near[1]*ploty_near + l_fit_near[2]
                cv2.polylines(out_img, np.int32([np.transpose(np.vstack([l_fitx_near, ploty_near]))]), False, (0, 0, 255), 3)
            if valid_r_near:
                r_fitx_near = r_fit_near[0]*ploty_near**2 + r_fit_near[1]*ploty_near + r_fit_near[2]
                cv2.polylines(out_img, np.int32([np.transpose(np.vstack([r_fitx_near, ploty_near]))]), False, (255, 0, 0), 3)

            if valid_l_far:
                l_fitx_far = l_fit_far[0]*ploty_far**2 + l_fit_far[1]*ploty_far + l_fit_far[2]
                cv2.polylines(out_img, np.int32([np.transpose(np.vstack([l_fitx_far, ploty_far]))]), False, (0, 0, 255), 2)
            if valid_r_far:
                r_fitx_far = r_fit_far[0]*ploty_far**2 + r_fit_far[1]*ploty_far + r_fit_far[2]
                cv2.polylines(out_img, np.int32([np.transpose(np.vstack([r_fitx_far, ploty_far]))]), False, (255, 0, 0), 2)

            if self.best_center_near is not None and y0_near is not None and y1_near is not None:
                py = ploty_near[(ploty_near >= y0_near) & (ploty_near <= y1_near)]
                if py.size >= 2:
                    c_fitx_near = self.eval_poly(self.best_center_near, py)
                    cv2.polylines(out_img, np.int32([np.transpose(np.vstack([c_fitx_near, py]))]), False, (0, 255, 255), 5)

            if self.best_center_far is not None and y0_far is not None and y1_far is not None:
                py = ploty_far[(ploty_far >= y0_far) & (ploty_far <= y1_far)]
                if py.size >= 2:
                    c_fitx_far = self.eval_poly(self.best_center_far, py)
                    cv2.polylines(out_img, np.int32([np.transpose(np.vstack([c_fitx_far, py]))]), False, (0, 255, 255), 5)

            if left_lane_inds.size > 0:
                out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [0, 0, 255]
            if right_lane_inds.size > 0:
                out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [255, 0, 0]

            cv2.line(out_img, (0, fit_limit_y), (self.output_w, fit_limit_y), (0, 0, 255), 2)
            cv2.putText(out_img, "MAX FIT LIMIT", (20, max(20, fit_limit_y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.line(out_img, (0, split_y), (self.output_w, split_y), (0, 255, 255), 2)
            cv2.putText(out_img, "SPLIT Y (Near / Far)", (20, max(20, split_y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.line(out_img, (0, offset_eval_y), (self.output_w, offset_eval_y), (180, 180, 180), 1)
            cv2.putText(out_img, "OFFSET EVAL Y", (20, max(20, offset_eval_y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            cv2.rectangle(out_img, (0, 0), (self.output_w, 60), (20, 20, 20), -1)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1 / dt if dt > 0 else 0)

            cv2.putText(out_img, f"FPS: {self.fps:.1f}", (20, 40),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

            if up["use_lidar"]:
                cv2.putText(out_img, "LIDAR ON", (self.output_w // 2 - 80, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (120, 220, 255), 1)
            else:
                cv2.putText(out_img, "LIDAR OFF (CAM MODE)", (self.output_w // 2 - 150, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (150, 150, 150), 1)

            cv2.putText(out_img, "Click lane to auto-pick color", (self.output_w - 380, 40),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1)

            ui_w, ui_h = 480, 360
            ui_x = self.output_w - ui_w - 20
            ui_y = 60
            cv2.rectangle(out_img, (ui_x, ui_y), (ui_x + ui_w, ui_y + ui_h), (30, 30, 30), -1)
            cv2.rectangle(out_img, (ui_x, ui_y), (ui_x + ui_w, ui_y + ui_h), (150, 150, 150), 2)

            if self.best_center_near is not None:
                a, b, c = self.best_center_near
                cv2.putText(out_img, f"[NEAR] Mode: {status_near}", (ui_x + 15, ui_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(out_img, f"a (Curve) : {a:.6f}", (ui_x + 15, ui_y + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(out_img, f"b (Angle) : {b:.4f}", (ui_x + 15, ui_y + 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(out_img, f"c (Offset): {c:.1f}", (ui_x + 15, ui_y + 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                cv2.putText(out_img, "[NEAR] Lost Line!", (ui_x + 15, ui_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.line(out_img, (ui_x + ui_w // 2, ui_y + 10), (ui_x + ui_w // 2, ui_y + 110), (100, 100, 100), 1)

            if self.best_center_far is not None:
                a_far = self.best_center_far[0]
                cv2.putText(out_img, f"[FAR] Mode: {status_far}", (ui_x + ui_w // 2 + 15, ui_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(out_img, f"a (Curve) : {a_far:.6f}", (ui_x + ui_w // 2 + 15, ui_y + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                cv2.putText(out_img, "[FAR] Lost Line!", (ui_x + ui_w // 2 + 15, ui_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.line(out_img, (ui_x, ui_y + 120), (ui_x + ui_w, ui_y + 120), (100, 100, 100), 1)

            if self.best_center_near is not None:
                y_eval = float(offset_eval_y)
                center_x_at_eval = self.eval_poly(self.best_center_near, y_eval)
                real_offset = float(center_x_at_eval - (self.output_w / 2.0))

                cv2.putText(out_img, "Steering Control Data", (ui_x + 15, ui_y + 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 255, 150), 1)
                cv2.putText(out_img, f"Offset@Y={offset_eval_y} : {real_offset:+.1f} px", (ui_x + 15, ui_y + 190),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.putText(out_img, f"Learned Width : {float(self.learned_lane_width):.1f} px", (ui_x + 15, ui_y + 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                cv2.putText(out_img,
                            f"Gate(da={self.gate_da:.4f}, db={self.gate_db:.1f}, dc={self.gate_dc:.0f})  Inlier<{self.inlier_residual_px:.0f}px",
                            (ui_x + 15, ui_y + 255), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

                steer_advice = "Straight"
                if self.best_center_far is not None:
                    if self.best_center_far[0] > 0.0002:
                        steer_advice = "TURN RIGHT AHEAD"
                    elif self.best_center_far[0] < -0.0002:
                        steer_advice = "TURN LEFT AHEAD"
                cv2.putText(out_img, f"Action: {steer_advice}", (ui_x + 15, ui_y + 310),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 100, 255), 3)

            original_display = processed_raw.copy()
            src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
            cv2.polylines(original_display, [src_pts_int], True, (0, 255, 0), 2)

            cv2.imshow(self.win_original, original_display)
            cv2.imshow(self.win_dashboard, out_img)

            k = cv2.waitKey(1) & 0xFF
            if k == 27 or k == ord('q'):
                self.is_running = False

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def shutdown(self):
        self.is_running = False


def main():
    rclpy.init()
    node = DriverDashboardHorizon()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    spin_ok = True

    def _spin():
        nonlocal spin_ok
        try:
            executor.spin()
        except Exception:
            spin_ok = False

    spin_thread = threading.Thread(target=_spin, daemon=True)
    spin_thread.start()

    try:
        node.run_gui_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        try:
            executor.shutdown()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
