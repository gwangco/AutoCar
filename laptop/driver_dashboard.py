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

        self.map_x = None
        self.map_y = None
        self.prev_fov_params = None

        self.output_w = 1280
        self.output_h = 720
        self.dst_pts = np.float32([[0, 0], [self.output_w, 0], [self.output_w, self.output_h], [0, self.output_h]])

        self.latest_compressed_data = None
        self.new_frame_available = False
        
        self.M = None
        self.Minv = None
        self.prev_bev_params = None

        self.fps = 0
        self.prev_time = time.time()

        self.best_center_near = None
        self.best_center_far = None
        self.alpha = 0.85  
        self.learned_lane_width = None 

        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_original  = "Original View (BEV Guide)"
        self.win_set_cam = "Set 1: Camera & BEV"
        self.win_set_lane = "Set 2: Lane & Lidar"

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)
        cv2.namedWindow(self.win_original, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_original, 640, 480)
        cv2.namedWindow(self.win_set_cam, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_cam, 450, 400)
        cv2.namedWindow(self.win_set_lane, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_set_lane, 450, 600)

        self.clicked_point = None
        cv2.setMouseCallback(self.win_dashboard, self.mouse_callback_event)

        self.init_trackbars()
        self.ui_params = {}

    def mouse_callback_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def init_trackbars(self):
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

        win2 = self.win_set_lane
        cv2.createTrackbar("Cut Horizon Y", win2, 0, 360, lambda x: None)
        cv2.createTrackbar("Max Fit Dist Y", win2, 250, 720, lambda x: None) 
        cv2.createTrackbar("Split Y (Near/Far)", win2, 500, 720, lambda x: None) 
        cv2.createTrackbar("Lane Width Init", win2, 600, 1200, lambda x: None) 
        cv2.createTrackbar("Use Lidar", win2, 0, 1, lambda x: None) 
        cv2.createTrackbar("Lidar Zoom", win2, 500, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move X", win2, 480, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move Y", win2, 500, 1000, lambda x: None)
        cv2.createTrackbar("Warn Dist", win2, 80, 200, lambda x: None)
        cv2.createTrackbar("Warn Width", win2, 30, 100, lambda x: None)
        cv2.createTrackbar("Lidar Flip", win2, 1, 1, lambda x: None)
        
        cv2.createTrackbar("Lane Color Min", win2, 5, 179, lambda x: None)
        cv2.createTrackbar("Lane Color Max", win2, 35, 179, lambda x: None)
        cv2.createTrackbar("Lane Vivid Min", win2, 52, 255, lambda x: None)
        cv2.createTrackbar("Lane Vivid Max", win2, 152, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Min", win2, 127, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Max", win2, 227, 255, lambda x: None)
        cv2.createTrackbar("Sliding Windows", win2, 12, 20, lambda x: None)
        cv2.createTrackbar("Window Margin", win2, 120, 300, lambda x: None)

    def fetch_all_trackbars(self):
        w1, w2 = self.win_set_cam, self.win_set_lane
        try:
            self.ui_params = {
                "use_lidar": cv2.getTrackbarPos("Use Lidar", w2) == 1,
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
                
                "cut_y": cv2.getTrackbarPos("Cut Horizon Y", w2),
                "fit_limit_y": cv2.getTrackbarPos("Max Fit Dist Y", w2),
                "split_y": cv2.getTrackbarPos("Split Y (Near/Far)", w2),
                "lane_width_init": cv2.getTrackbarPos("Lane Width Init", w2), 
                
                "hsv_lower": np.array([cv2.getTrackbarPos("Lane Color Min", w2),
                                       cv2.getTrackbarPos("Lane Vivid Min", w2),
                                       cv2.getTrackbarPos("Lane Light Min", w2)]),
                "hsv_upper": np.array([cv2.getTrackbarPos("Lane Color Max", w2),
                                       cv2.getTrackbarPos("Lane Vivid Max", w2),
                                       cv2.getTrackbarPos("Lane Light Max", w2)]),
                "nwindows": max(5, cv2.getTrackbarPos("Sliding Windows", w2)),
                "margin": max(40, cv2.getTrackbarPos("Window Margin", w2))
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
        pass 

    def smooth_fit(self, current_fit, best_fit):
        if current_fit is None:
            return best_fit
        if best_fit is None:
            return current_fit
        return self.alpha * best_fit + (1.0 - self.alpha) * current_fit

    def check_valid_lane(self, mask, y_pts, x_pts, min_pts=100, min_y_spread=80, max_curve=0.005):
        if np.sum(mask) < min_pts:
            return False, None
        
        y_spread = np.max(y_pts[mask]) - np.min(y_pts[mask])
        if y_spread < min_y_spread:
            return False, None
            
        valid_indices = np.where(mask)[0]
        if len(valid_indices) < 3:
            return False, None

        try:
            fit = np.polyfit(y_pts[mask], x_pts[mask], 2)
            if abs(fit[0]) > max_curve:  
                return False, None
            return True, fit
        except np.linalg.LinAlgError:
            return False, None

    def run_gui_loop(self):
        while self.is_running and rclpy.ok():
            compressed_data = None
            with self.data_lock:
                if self.new_frame_available:
                    compressed_data = self.latest_compressed_data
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

            if self.learned_lane_width is None:
                self.learned_lane_width = up["lane_width_init"]

            fov_params = (w, h, up["cx_cam"], up["cy_cam"], up["omega"], up["zoom"])

            if up["use_undistort"]:
                if self.prev_fov_params != fov_params:
                    self.map_x, self.map_y = self.generate_fov_map(*fov_params)
                    self.prev_fov_params = fov_params
                processed_raw = cv2.remap(raw, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            else:
                processed_raw = raw

            cx_bev = w // 2 
            shifted_cx = cx_bev + up["cx_offset"]

            bev_params = (up["w_top"], up["w_btm"], up["y_top"], up["y_btm"], shifted_cx)
            src_pts = np.float32([
                [shifted_cx - up["w_top"], up["y_top"]],
                [shifted_cx + up["w_top"], up["y_top"]],
                [shifted_cx + up["w_btm"], up["y_btm"]],
                [shifted_cx - up["w_btm"], up["y_btm"]]
            ])
            
            if bev_params != self.prev_bev_params:
                self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
                self.Minv = cv2.getPerspectiveTransform(self.dst_pts, src_pts)
                self.prev_bev_params = bev_params

            final_view = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))
            
            cut_y = up["cut_y"]
            if cut_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, cut_y), (0, 0, 0), -1)

            out_img = final_view.copy() 

            if self.clicked_point is not None:
                cx, cy = self.clicked_point
                self.clicked_point = None
                if 0 <= cx < self.output_w and 0 <= cy < self.output_h:
                    pixel_bgr = final_view[cy, cx]
                    pixel_hsv = cv2.cvtColor(np.uint8([[pixel_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
                    p_h, p_s, p_v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                    margin_h, margin_s, margin_v = 15, 50, 50
                    w2 = self.win_set_lane
                    cv2.setTrackbarPos("Lane Color Min", w2, max(0, p_h - margin_h))
                    cv2.setTrackbarPos("Lane Color Max", w2, min(179, p_h + margin_h))
                    cv2.setTrackbarPos("Lane Vivid Min", w2, max(0, p_s - margin_s))
                    cv2.setTrackbarPos("Lane Vivid Max", w2, min(255, p_s + margin_s))
                    cv2.setTrackbarPos("Lane Light Min", w2, max(0, p_v - margin_v))
                    cv2.setTrackbarPos("Lane Light Max", w2, min(255, p_v + margin_v))

            fit_limit_y = max(up["fit_limit_y"], cut_y)
            split_y = max(fit_limit_y + 80, min(up["split_y"], self.output_h - 50))

            hsv = cv2.cvtColor(final_view, cv2.COLOR_BGR2HSV)
            binary_mask = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])
            
            kernel = np.ones((5,5), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

            binary_mask[:fit_limit_y, :] = 0
            binary_warped = binary_mask // 255 

            histogram = np.sum(binary_warped[int(self.output_h*2/3):, :], axis=0)
            midpoint = int(histogram.shape[0] // 2)
            
            leftx_base = np.argmax(histogram[:midpoint])
            rightx_base = np.argmax(histogram[midpoint:]) + midpoint

            nwindows = up["nwindows"]
            window_height = int((self.output_h - fit_limit_y) // nwindows)
            
            nonzero = binary_warped.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])

            leftx_current = leftx_base
            rightx_current = rightx_base
            base_margin = up["margin"]
            minpix = 40 
            min_safe_dist = 200 

            left_lane_inds = []
            right_lane_inds = []

            left_dx, right_dx = 0, 0
            prev_leftx, prev_rightx = leftx_current, rightx_current

            for window in range(nwindows):
                win_y_low = self.output_h - (window + 1) * window_height
                win_y_high = self.output_h - window * window_height
                
                # [핵심 수정 1] 급커브 대응 동적 마진 대폭 강화 (0.8 -> 1.5)
                # 커브가 급할수록 다음 윈도우에서 찾아야 할 좌우 범위(margin)를 넓게 펼칩니다.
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
                    new_lx = np.mean(nonzerox[good_left_inds])
                    new_rx = np.mean(nonzerox[good_right_inds])
                    if new_rx - new_lx > min_safe_dist:
                        left_dx = new_lx - prev_leftx
                        right_dx = new_rx - prev_rightx
                        leftx_current = new_lx
                        rightx_current = new_rx
                        prev_leftx = new_lx
                        prev_rightx = new_rx
                    else:
                        left_dx *= 0.2; right_dx *= 0.2
                        leftx_current += left_dx; rightx_current += right_dx
                elif found_l and not found_r:
                    new_lx = np.mean(nonzerox[good_left_inds])
                    left_dx = new_lx - prev_leftx
                    leftx_current = new_lx
                    prev_leftx = new_lx
                    
                    rightx_current = leftx_current + self.learned_lane_width
                    right_dx = left_dx
                    prev_rightx = rightx_current
                elif found_r and not found_l:
                    new_rx = np.mean(nonzerox[good_right_inds])
                    right_dx = new_rx - prev_rightx
                    rightx_current = new_rx
                    prev_rightx = new_rx
                    
                    leftx_current = rightx_current - self.learned_lane_width
                    left_dx = right_dx
                    prev_leftx = leftx_current
                else:
                    left_dx *= 0.2; right_dx *= 0.2
                    leftx_current += left_dx; rightx_current += right_dx

                leftx_current = max(0, min(self.output_w, leftx_current))
                rightx_current = max(0, min(self.output_w, rightx_current))

                if rightx_current - leftx_current < min_safe_dist:
                    mid = (leftx_current + rightx_current) / 2.0
                    leftx_current = max(0, mid - min_safe_dist / 2.0)
                    rightx_current = min(self.output_w, mid + min_safe_dist / 2.0)

            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)

            leftx = nonzerox[left_lane_inds]
            lefty = nonzeroy[left_lane_inds]
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]

            mask_l_near = lefty >= split_y
            mask_r_near = righty >= split_y
            mask_l_far = (lefty < split_y) & (lefty >= fit_limit_y)
            mask_r_far = (righty < split_y) & (righty >= fit_limit_y)

            # [핵심 수정 2] 곡률(max_curve) 및 최소 픽셀 범위(min_y_spread) 조건 대폭 완화
            # 기존 max_curve 0.005 -> 0.08 로 크게 늘려 급격히 휘어지는 궤적도 수용합니다.
            # y_spread도 60 -> 30으로 줄여 화면 옆으로 빠르게 사라지는 커브도 유효하게 처리합니다.
            valid_l_near, l_fit_near = self.check_valid_lane(mask_l_near, lefty, leftx, min_pts=40, min_y_spread=30, max_curve=0.08)
            valid_r_near, r_fit_near = self.check_valid_lane(mask_r_near, righty, rightx, min_pts=40, min_y_spread=30, max_curve=0.08)
            
            valid_l_far, l_fit_far = self.check_valid_lane(mask_l_far, lefty, leftx, min_pts=15, min_y_spread=15, max_curve=0.15)
            valid_r_far, r_fit_far = self.check_valid_lane(mask_r_far, righty, rightx, min_pts=15, min_y_spread=15, max_curve=0.15)

            if valid_l_near and valid_r_near:
                bot_y = self.output_h
                l_x_bot = l_fit_near[0]*bot_y**2 + l_fit_near[1]*bot_y + l_fit_near[2]
                r_x_bot = r_fit_near[0]*bot_y**2 + r_fit_near[1]*bot_y + r_fit_near[2]
                detected_width = abs(r_x_bot - l_x_bot)
                
                if 200 < detected_width < 1000:
                    self.learned_lane_width = 0.95 * self.learned_lane_width + 0.05 * detected_width

            center_fit_near = None
            status_near = "NONE"
            if valid_l_near and valid_r_near:
                center_fit_near = (l_fit_near + r_fit_near) / 2.0
                status_near = "BOTH"
            elif valid_l_near:
                center_fit_near = l_fit_near.copy()
                center_fit_near[2] += self.learned_lane_width / 2.0 
                status_near = "LEFT ONLY"
            elif valid_r_near:
                center_fit_near = r_fit_near.copy()
                center_fit_near[2] -= self.learned_lane_width / 2.0
                status_near = "RIGHT ONLY"

            center_fit_far = None
            status_far = "NONE"
            if valid_l_far and valid_r_far:
                center_fit_far = (l_fit_far + r_fit_far) / 2.0
                status_far = "BOTH"
            elif valid_l_far:
                center_fit_far = l_fit_far.copy()
                center_fit_far[2] += self.learned_lane_width / 2.0
                status_far = "LEFT ONLY"
            elif valid_r_far:
                center_fit_far = r_fit_far.copy()
                center_fit_far[2] -= self.learned_lane_width / 2.0
                status_far = "RIGHT ONLY"

            self.best_center_near = self.smooth_fit(center_fit_near, self.best_center_near)
            self.best_center_far = self.smooth_fit(center_fit_far, self.best_center_far)

            ploty_near = np.linspace(split_y, self.output_h - 1, int(self.output_h - split_y))
            ploty_far = np.linspace(fit_limit_y, split_y - 1, int(split_y - fit_limit_y))
            
            if valid_l_near:
                l_fitx_near = l_fit_near[0]*ploty_near**2 + l_fit_near[1]*ploty_near + l_fit_near[2]
                cv2.polylines(out_img, np.int_([np.transpose(np.vstack([l_fitx_near, ploty_near]))]), False, (0, 0, 255), 3)
            if valid_r_near:
                r_fitx_near = r_fit_near[0]*ploty_near**2 + r_fit_near[1]*ploty_near + r_fit_near[2]
                cv2.polylines(out_img, np.int_([np.transpose(np.vstack([r_fitx_near, ploty_near]))]), False, (255, 0, 0), 3)
            
            if self.best_center_near is not None:
                c_fitx_near = self.best_center_near[0]*ploty_near**2 + self.best_center_near[1]*ploty_near + self.best_center_near[2]
                cv2.polylines(out_img, np.int_([np.transpose(np.vstack([c_fitx_near, ploty_near]))]), False, (0, 255, 255), 5)

            if valid_l_far:
                l_fitx_far = l_fit_far[0]*ploty_far**2 + l_fit_far[1]*ploty_far + l_fit_far[2]
                cv2.polylines(out_img, np.int_([np.transpose(np.vstack([l_fitx_far, ploty_far]))]), False, (0, 0, 255), 2)
            if valid_r_far:
                r_fitx_far = r_fit_far[0]*ploty_far**2 + r_fit_far[1]*ploty_far + r_fit_far[2]
                cv2.polylines(out_img, np.int_([np.transpose(np.vstack([r_fitx_far, ploty_far]))]), False, (255, 0, 0), 2)

            if self.best_center_far is not None:
                c_fitx_far = self.best_center_far[0]*ploty_far**2 + self.best_center_far[1]*ploty_far + self.best_center_far[2]
                cv2.polylines(out_img, np.int_([np.transpose(np.vstack([c_fitx_far, ploty_far]))]), False, (0, 255, 255), 5)

            ui_w = 480
            ui_h = 360
            ui_x = self.output_w - ui_w - 20
            ui_y = 60
            
            cv2.rectangle(out_img, (ui_x, ui_y), (ui_x + ui_w, ui_y + ui_h), (30, 30, 30), -1)
            cv2.rectangle(out_img, (ui_x, ui_y), (ui_x + ui_w, ui_y + ui_h), (150, 150, 150), 2)

            if self.best_center_near is not None:
                a, b, c = self.best_center_near
                cv2.putText(out_img, f"[NEAR] Mode: {status_near}", (ui_x + 15, ui_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(out_img, f"a (Curve) : {a:.6f}", (ui_x + 15, ui_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(out_img, f"b (Angle) : {b:.4f}", (ui_x + 15, ui_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(out_img, f"c (Offset): {c:.1f}", (ui_x + 15, ui_y + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                cv2.putText(out_img, "[NEAR] Lost Line!", (ui_x + 15, ui_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.line(out_img, (ui_x + ui_w//2, ui_y + 10), (ui_x + ui_w//2, ui_y + 110), (100, 100, 100), 1)

            if self.best_center_far is not None:
                a_far = self.best_center_far[0]
                cv2.putText(out_img, f"[FAR] Mode: {status_far}", (ui_x + ui_w//2 + 15, ui_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(out_img, f"a (Curve) : {a_far:.6f}", (ui_x + ui_w//2 + 15, ui_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                cv2.putText(out_img, "[FAR] Lost Line!", (ui_x + ui_w//2 + 15, ui_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.line(out_img, (ui_x, ui_y + 120), (ui_x + ui_w, ui_y + 120), (100, 100, 100), 1)

            if self.best_center_near is not None:
                car_y = self.output_h
                center_x_at_car = self.best_center_near[0]*(car_y**2) + self.best_center_near[1]*car_y + self.best_center_near[2]
                real_offset = center_x_at_car - (self.output_w / 2)
                
                cv2.putText(out_img, "Steering Control Data", (ui_x + 15, ui_y + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 255, 150), 1)
                cv2.putText(out_img, f"Bumper Offset : {real_offset:.1f} px", (ui_x + 15, ui_y + 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.putText(out_img, f"Learned Width : {self.learned_lane_width:.1f} px", (ui_x + 15, ui_y + 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                
                cv2.line(out_img, (ui_x, ui_y + 260), (ui_x + ui_w, ui_y + 260), (100, 100, 100), 1)

                steer_advice = "Straight"
                if self.best_center_far is not None:
                    if self.best_center_far[0] > 0.0002: steer_advice = "TURN RIGHT AHEAD"
                    elif self.best_center_far[0] < -0.0002: steer_advice = "TURN LEFT AHEAD"
                    
                cv2.putText(out_img, f"Action: {steer_advice}", (ui_x + 15, ui_y + 310), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 100, 255), 3)

            out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [0, 0, 255]
            out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [255, 0, 0]

            cv2.line(out_img, (0, fit_limit_y), (self.output_w, fit_limit_y), (0, 0, 255), 2) 
            cv2.putText(out_img, "MAX FIT LIMIT", (20, fit_limit_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.line(out_img, (0, split_y), (self.output_w, split_y), (0, 255, 255), 2)
            cv2.putText(out_img, "SPLIT Y (Near / Far)", (20, split_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.rectangle(out_img, (0, 0), (self.output_w, 60), (20, 20, 20), -1)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1/dt if dt>0 else 0)

            cv2.putText(out_img, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)
            cv2.putText(out_img, "LIDAR OFF (CAM MODE)", (self.output_w//2-150, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (150, 150, 150), 1)

            original_display = processed_raw.copy()
            src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
            cv2.polylines(original_display, [src_pts_int], True, (0, 255, 0), 2)
            cv2.imshow(self.win_original, original_display)
            cv2.imshow(self.win_dashboard, out_img)
            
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