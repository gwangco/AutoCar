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

        self.base_K = np.array([[396.013, 0.0, 286.071], [0.0, 527.673, 253.892], [0.0, 0.0, 1.0]])
        self.base_D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])
        self.base_w, self.base_h = 640, 480
        
        self.K = None
        self.new_K = None
        self.map1 = None
        self.map2 = None
        self.prev_calib_params = None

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
        cv2.resizeWindow(self.win_settings, 500, 900)

        self.init_trackbars()

    def init_trackbars(self):
        win = self.win_settings
        cv2.createTrackbar("Center X Offset", win, 500, 1000, lambda x: None)
        cv2.createTrackbar("View Top W", win, 200, 800, lambda x: None)
        cv2.createTrackbar("View Btm W", win, 500, 800, lambda x: None)
        cv2.createTrackbar("View Top Y", win, 300, 540, lambda x: None)
        cv2.createTrackbar("View Btm Y", win, 540, 540, lambda x: None)
        
        cv2.createTrackbar("Use Undistort", win, 1, 1, lambda x: None) 
        cv2.createTrackbar("Distort K1 Offset", win, 500, 1000, lambda x: None)
        cv2.createTrackbar("Distort K2 Offset", win, 500, 1000, lambda x: None)
        cv2.createTrackbar("Alpha (FOV)", win, 0, 100, lambda x: None)
        
        cv2.createTrackbar("Lidar Zoom", win, 500, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move X", win, 480, 1000, lambda x: None)
        cv2.createTrackbar("Lidar Move Y", win, 500, 1000, lambda x: None)
        
        # 기본값을 200 정도로 올려서 연산 영역 축소 권장
        cv2.createTrackbar("Cut Sky", win, 200, 500, lambda x: None) 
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

    def robust_polyfit(self, y_data, x_data):
        if len(y_data) < 10: 
            return None
        y_arr = np.array(y_data)
        x_arr = np.array(x_data)
        
        try:
            p_init = np.polyfit(y_arr, x_arr, 2)
            x_pred = np.polyval(p_init, y_arr)
            err = np.abs(x_arr - x_pred)
            
            threshold = np.percentile(err, 80)
            inliers = err <= threshold
            
            if np.sum(inliers) >= 10:
                p_final = np.polyfit(y_arr[inliers], x_arr[inliers], 2)
            else:
                p_final = p_init
            
            return p_final
        except np.linalg.LinAlgError:
            return None

    def cam_callback(self, data):
        if not self.is_running:
            return
        with self.data_lock:
            self.latest_compressed_data = data.data
            self.new_frame_available = True

    def lidar_callback(self, msg):
        if not self.is_running:
            return
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        with self.data_lock:
            self.scan_ranges = ranges
            self.scan_angles = angles

    def run_gui_loop(self):
        while self.is_running and rclpy.ok():
            compressed_data = None
            scan_ranges = None
            scan_angles = None

            with self.data_lock:
                if self.new_frame_available:
                    compressed_data = self.latest_compressed_data
                    scan_ranges = self.scan_ranges.copy()
                    scan_angles = self.scan_angles.copy()
                    self.new_frame_available = False
            
            if compressed_data is None:
                time.sleep(0.005) 
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.is_running = False
                    break
                continue

            np_arr = np.frombuffer(compressed_data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None:
                continue

            h, w = raw.shape[:2]
            win = self.win_settings

            use_undistort = cv2.getTrackbarPos("Use Undistort", win) == 1
            k1_off = (cv2.getTrackbarPos("Distort K1 Offset", win) - 500) / 1000.0
            k2_off = (cv2.getTrackbarPos("Distort K2 Offset", win) - 500) / 1000.0
            alpha = cv2.getTrackbarPos("Alpha (FOV)", win) / 100.0

            calib_params = (use_undistort, w, k1_off, k2_off, alpha)

            if use_undistort:
                if self.prev_calib_params != calib_params:
                    current_D = self.base_D.copy()
                    current_D[0] += k1_off
                    current_D[1] += k2_off
                    
                    sw, sh = w / self.base_w, h / self.base_h
                    self.K = self.base_K.copy()
                    self.K[0, 0] *= sw; self.K[0, 2] *= sw
                    self.K[1, 1] *= sh; self.K[1, 2] *= sh
                    
                    self.new_K, roi = cv2.getOptimalNewCameraMatrix(self.K, current_D, (w, h), alpha)
                    self.map1, self.map2 = cv2.initUndistortRectifyMap(self.K, current_D, None, self.new_K, (w, h), cv2.CV_16SC2)
                    self.prev_calib_params = calib_params
                
                processed_raw = cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)
                cx_bev = int(self.new_K[0, 2])
            else:
                processed_raw = raw.copy()
                cx_bev = w // 2
            
            proc_h, proc_w = processed_raw.shape[:2]

            w_top = cv2.getTrackbarPos("View Top W", win)
            w_btm = cv2.getTrackbarPos("View Btm W", win)
            y_top = cv2.getTrackbarPos("View Top Y", win)
            y_btm = cv2.getTrackbarPos("View Btm Y", win)
            
            cx_offset = cv2.getTrackbarPos("Center X Offset", win) - 500
            shifted_cx = cx_bev + cx_offset

            bev_params = (w_top, w_btm, y_top, y_btm, shifted_cx)

            src_pts = np.float32([
                [shifted_cx - w_top, y_top],
                [shifted_cx + w_top, y_top],
                [shifted_cx + w_btm, y_btm],
                [shifted_cx - w_btm, y_btm]
            ])
            
            src_pts[:, 0] = np.clip(src_pts[:, 0], 0, proc_w - 1)
            src_pts[:, 1] = np.clip(src_pts[:, 1], 0, proc_h - 1)

            if bev_params != self.prev_bev_params:
                self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
                self.prev_bev_params = bev_params

            bev = cv2.warpPerspective(processed_raw, self.M, (self.output_w, self.output_h))
            final_view = bev

            original_display = processed_raw.copy()
            src_pts_int = np.int32(src_pts).reshape((-1, 1, 2))
            cv2.polylines(original_display, [src_pts_int], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.imshow(self.win_original, original_display)

            # --- [최적화 핵심] 연산 영역 자르기 (ROI) ---
            horizon_y = cv2.getTrackbarPos("Cut Sky", win)
            horizon_y = max(0, min(horizon_y, self.output_h - 10)) # 에러 방지용 제한

            if horizon_y > 0:
                cv2.rectangle(final_view, (0, 0), (self.output_w, horizon_y), (0, 0, 0), -1)

            # 화면 전체가 아니라 horizon_y 아래쪽만 처리해서 속도 극대화
            roi_view = final_view[horizon_y:, :] 
            
            hsv = cv2.cvtColor(roi_view, cv2.COLOR_BGR2HSV)

            lower = np.array([cv2.getTrackbarPos("Lane Color Min", win),
                              cv2.getTrackbarPos("Lane Vivid Min", win),
                              cv2.getTrackbarPos("Lane Light Min", win)])
            upper = np.array([cv2.getTrackbarPos("Lane Color Max", win),
                              cv2.getTrackbarPos("Lane Vivid Max", win),
                              cv2.getTrackbarPos("Lane Light Max", win)])

            mask_roi = cv2.inRange(hsv, lower, upper)
            # Dilate 횟수를 줄여서 연산 속도 향상
            mask_roi = cv2.dilate(mask_roi, None, iterations=1) 

            # 전체 크기의 mask로 다시 복구
            mask = np.zeros((self.output_h, self.output_w), dtype=np.uint8)
            mask[horizon_y:, :] = mask_roi

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            lane_overlay = final_view.copy()

            left_pts_x, left_pts_y = [], []
            right_pts_x, right_pts_y = [], []

            mid_x = self.output_w // 2
            cv2.line(final_view, (mid_x, horizon_y), (mid_x, self.output_h), (100, 100, 100), 1)

            for cnt in contours:
                if cv2.contourArea(cnt) > 150:
                    x_box, y_box, w_box, h_box = cv2.boundingRect(cnt)
                    cx_box = x_box + w_box // 2
                    
                    cv2.rectangle(final_view, (x_box, y_box), (x_box+w_box, y_box+h_box), (255, 255, 0), 2)
                    cv2.drawContours(lane_overlay, [cnt], -1, (0, 255, 127), -1)

                    # [최적화] 추출하는 점의 개수를 줄임 (간격을 5 -> 10으로 늘림)
                    pts = cnt.reshape(-1, 2)[::10] 
                    
                    if cx_box < mid_x:
                        left_pts_x.extend(pts[:, 0]); left_pts_y.extend(pts[:, 1])
                    else:
                        right_pts_x.extend(pts[:, 0]); right_pts_y.extend(pts[:, 1])

            cv2.addWeighted(lane_overlay, 0.3, final_view, 0.7, 0, final_view)

            lane_width_px = cv2.getTrackbarPos("Lane Width PX", win)
            if lane_width_px <= 0: lane_width_px = 600
            half_width = lane_width_px // 2

            left_poly = self.robust_polyfit(left_pts_y, left_pts_x) if len(left_pts_x) > 0 else None
            right_poly = self.robust_polyfit(right_pts_y, right_pts_x) if len(right_pts_x) > 0 else None

            center_poly = None
            if left_poly is not None and right_poly is not None:
                center_poly = (left_poly + right_poly) / 2.0
            elif left_poly is not None:
                center_poly = left_poly.copy()
                center_poly[2] += half_width
            elif right_poly is not None:
                center_poly = right_poly.copy()
                center_poly[2] -= half_width

            ui_box_w, ui_box_h = 360, 130
            ui_x = self.output_w - ui_box_w - 20
            ui_y = 80
            cv2.rectangle(final_view, (ui_x, ui_y), (ui_x + ui_box_w, ui_y + ui_box_h), (30, 30, 30), -1)
            cv2.rectangle(final_view, (ui_x, ui_y), (ui_x + ui_box_w, ui_y + ui_box_h), (150, 150, 150), 2)

            if center_poly is not None:
                plot_y = np.linspace(max(horizon_y, 0), self.output_h, 50)
                plot_x = np.polyval(center_poly, plot_y)
                pts = np.vstack((plot_x, plot_y)).astype(np.int32).T
                cv2.polylines(final_view, [pts], isClosed=False, color=(0, 165, 255), thickness=6)
                
                a, b, c_val = center_poly
                offset_from_center = c_val - mid_x
                cv2.putText(final_view, f"Curve (a) : {a:.5f}", (ui_x + 15, ui_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(final_view, f"Angle (b) : {b:.3f}", (ui_x + 15, ui_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(final_view, f"Offset(c): {offset_from_center:.1f} px", (ui_x + 15, ui_y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(final_view, "Fitting Failed", (ui_x + 70, ui_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            scale = cv2.getTrackbarPos("Lidar Zoom", win)
            lidar_center_x = self.output_w//2 + (cv2.getTrackbarPos("Lidar Move X", win)-500)
            lidar_bottom_y = self.output_h + (cv2.getTrackbarPos("Lidar Move Y", win)-500)
            roi_front_m = cv2.getTrackbarPos("Warn Dist", win)/100.0
            roi_side_m  = cv2.getTrackbarPos("Warn Width", win)/100.0
            
            roi_w_px = int(roi_side_m*scale)
            roi_h_px = int(roi_front_m*scale)
            self.warning_level = 0

            if scan_ranges is not None and len(scan_ranges) > 0:
                valid = (scan_ranges>0.05)&(scan_ranges<5.0)&np.isfinite(scan_ranges)
                r = scan_ranges[valid]
                theta = scan_angles[valid] + (np.pi if cv2.getTrackbarPos("Lidar Flip", win)==1 else 0)
                x, y = r*np.cos(theta), r*np.sin(theta)
                u = (lidar_center_x - (y*scale)).astype(np.int32)
                v = (lidar_bottom_y - (x*scale)).astype(np.int32)
                screen = (u>=0)&(u<self.output_w)&(v>horizon_y)&(v<self.output_h)
                x_f, y_f, u_f, v_f = x[screen], y[screen], u[screen], v[screen]
                roi_mask = (x_f>0)&(x_f<roi_front_m)&(np.abs(y_f)<roi_side_m)
                
                safe_u, safe_v = u_f[~roi_mask], v_f[~roi_mask]
                final_view[safe_v, safe_u] = (150, 150, 150)
                final_view[safe_v, np.clip(safe_u+1, 0, self.output_w-1)] = (150, 150, 150)
                final_view[np.clip(safe_v+1, 0, self.output_h-1), safe_u] = (150, 150, 150)

                if np.sum(roi_mask) > 5:
                    self.min_dist = np.min(x_f[roi_mask])
                    if self.min_dist < 0.5: self.warning_level=2
                    elif self.min_dist < 0.8: self.warning_level=1
                    for uu, vv in zip(u_f[roi_mask], v_f[roi_mask]):
                        cv2.circle(final_view, (uu, vv), 5, (0, 0, 255), -1)

            box_color = (0, 0, 255) if self.warning_level==2 else (0, 165, 255) if self.warning_level==1 else (200, 200, 200)
            thickness = 3 if self.warning_level else 1
            cv2.rectangle(final_view, (lidar_center_x-roi_w_px, lidar_bottom_y-roi_h_px),
                                       (lidar_center_x+roi_w_px, lidar_bottom_y), box_color, thickness)

            header_h = 60
            cv2.rectangle(final_view, (0, 0), (self.output_w, header_h), (20, 20, 20), -1)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1/dt if dt>0 else 0)

            cv2.putText(final_view, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)
            cv2.putText(final_view, f"L_Pts:{len(left_pts_x)} R_Pts:{len(right_pts_x)}", (200, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 1)

            if self.warning_level == 2:
                cv2.putText(final_view, f"STOP {self.min_dist*100:.0f}cm", (self.output_w//2-120, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
            elif self.warning_level == 1:
                cv2.putText(final_view, f"SLOW {self.min_dist*100:.0f}cm", (self.output_w//2-120, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 165, 255), 2)
            else:
                cv2.putText(final_view, "STATUS: SAFE", (self.output_w//2-120, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 1)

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
    
    try: 
        node.run_gui_loop()
    except KeyboardInterrupt: 
        node.is_running = False
    finally:
        node.is_running = False
        cv2.destroyAllWindows()
        if rclpy.ok():
            executor.shutdown()
            node.destroy_node()
            try:
                rclpy.shutdown()
            except Exception:
                pass
        ros_thread.join(timeout=1.0)

if __name__=='__main__':
    main()