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
        
        self.scan_ranges = np.array([])
        self.scan_angles = np.array([])
        self.prev_bev_params = None
        self.M = None
        self.Minv = None # Inverse Perspective Transform (원래 시점으로 되돌릴 때 사용)

        self.warning_level = 0
        self.min_dist = 99.0
        self.fps = 0
        self.prev_time = time.time()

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
        cv2.resizeWindow(self.win_set_lane, 450, 500)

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
        cv2.createTrackbar("Max Fit Dist Y", win2, 345, 720, lambda x: None) 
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
        
        # 슬라이딩 윈도우 관련 파라미터 추가 (기존 Lane Width 대체)
        cv2.createTrackbar("Sliding Windows", win2, 9, 20, lambda x: None)
        cv2.createTrackbar("Window Margin", win2, 100, 300, lambda x: None)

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
                
                "fit_limit_y": cv2.getTrackbarPos("Max Fit Dist Y", w2),
                
                "lidar_zoom": cv2.getTrackbarPos("Lidar Zoom", w2),
                "lidar_x": cv2.getTrackbarPos("Lidar Move X", w2) - 500,
                "lidar_y": cv2.getTrackbarPos("Lidar Move Y", w2) - 500,
                "warn_dist": cv2.getTrackbarPos("Warn Dist", w2) / 100.0,
                "warn_width": cv2.getTrackbarPos("Warn Width", w2) / 100.0,
                "lidar_flip": cv2.getTrackbarPos("Lidar Flip", w2) == 1,
                "hsv_lower": np.array([cv2.getTrackbarPos("Lane Color Min", w2),
                                       cv2.getTrackbarPos("Lane Vivid Min", w2),
                                       cv2.getTrackbarPos("Lane Light Min", w2)]),
                "hsv_upper": np.array([cv2.getTrackbarPos("Lane Color Max", w2),
                                       cv2.getTrackbarPos("Lane Vivid Max", w2),
                                       cv2.getTrackbarPos("Lane Light Max", w2)]),
                "nwindows": max(2, cv2.getTrackbarPos("Sliding Windows", w2)),
                "margin": max(20, cv2.getTrackbarPos("Window Margin", w2))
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
            out_img = final_view.copy() # 슬라이딩 윈도우 시각화용 캔버스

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

            fit_limit_y = up["fit_limit_y"]

            # ---------------------------------------------------------
            # [수정] 컬러 필터링 및 이진화 (Binary Image)
            # ---------------------------------------------------------
            hsv = cv2.cvtColor(final_view, cv2.COLOR_BGR2HSV)
            binary_mask = cv2.inRange(hsv, up["hsv_lower"], up["hsv_upper"])
            
            # 노이즈 제거 (Morphology)
            kernel = np.ones((5,5), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

            # Fit Limit Y 위쪽은 무시 (0으로 채움)
            binary_mask[:fit_limit_y, :] = 0
            binary_warped = binary_mask // 255 # 0 또는 1의 값으로 변경

            # ---------------------------------------------------------
            # [혁신] 히스토그램 기반 시작점 탐색 및 슬라이딩 윈도우
            # ---------------------------------------------------------
            # 화면 하단 절반의 픽셀 분포(히스토그램)를 구합니다.
            histogram = np.sum(binary_warped[self.output_h//2:, :], axis=0)
            midpoint = int(histogram.shape[0] // 2)
            
            # 좌/우측에서 가장 픽셀이 많이 모인 곳의 X 좌표를 시작점으로 잡습니다.
            leftx_base = np.argmax(histogram[:midpoint])
            rightx_base = np.argmax(histogram[midpoint:]) + midpoint

            nwindows = up["nwindows"]
            window_height = int((self.output_h - fit_limit_y) // nwindows)
            
            nonzero = binary_warped.nonzero()
            nonzeroy = np.array(nonzero[0])
            nonzerox = np.array(nonzero[1])

            leftx_current = leftx_base
            rightx_current = rightx_base
            margin = up["margin"]
            minpix = 50 # 윈도우 내 최소 픽셀 수 제한

            left_lane_inds = []
            right_lane_inds = []

            # 윈도우 슬라이딩 루프
            for window in range(nwindows):
                win_y_low = self.output_h - (window + 1) * window_height
                win_y_high = self.output_h - window * window_height
                
                win_xleft_low = leftx_current - margin
                win_xleft_high = leftx_current + margin
                win_xright_low = rightx_current - margin
                win_xright_high = rightx_current + margin

                # 시각화: 윈도우 박스 그리기
                cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
                cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)

                # 윈도우 안의 유효한 픽셀 인덱스 추출
                good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                                  (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
                good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                                   (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

                left_lane_inds.append(good_left_inds)
                right_lane_inds.append(good_right_inds)

                # 픽셀이 minpix보다 많으면 다음 윈도우의 중심 X좌표를 이동(업데이트)
                if len(good_left_inds) > minpix:
                    leftx_current = int(np.mean(nonzerox[good_left_inds]))
                if len(good_right_inds) > minpix:
                    rightx_current = int(np.mean(nonzerox[good_right_inds]))

            # 배열 병합
            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)

            leftx = nonzerox[left_lane_inds]
            lefty = nonzeroy[left_lane_inds]
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]

            # ---------------------------------------------------------
            # 독립적 2차 다항식 피팅 및 시각화
            # ---------------------------------------------------------
            left_fit = np.polyfit(lefty, leftx, 2) if len(lefty) > 0 else None
            right_fit = np.polyfit(righty, rightx, 2) if len(righty) > 0 else None

            ploty = np.linspace(fit_limit_y, self.output_h - 1, self.output_h - fit_limit_y)
            
            ui_x, ui_y, ui_box_w, ui_box_h = self.output_w - 380, 80, 360, 130
            cv2.rectangle(out_img, (ui_x, ui_y), (ui_x + ui_box_w, ui_y + ui_box_h), (30, 30, 30), -1)
            cv2.rectangle(out_img, (ui_x, ui_y), (ui_x + ui_box_w, ui_y + ui_box_h), (150, 150, 150), 2)

            if left_fit is not None and right_fit is not None:
                # 피팅된 곡선 X 좌표 계산
                left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
                right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]

                # 주행 가능 영역(Drivable Area) 채우기
                pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
                pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
                pts = np.hstack((pts_left, pts_right))
                
                # 폴리곤을 그리기 위한 빈 캔버스 생성 및 합성 (투명도 효과)
                color_warp = np.zeros_like(out_img).astype(np.uint8)
                cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))
                out_img = cv2.addWeighted(out_img, 1, color_warp, 0.3, 0)

                # 피팅된 차선 궤적 그리기
                cv2.polylines(out_img, np.int_([pts_left]), False, (0, 0, 255), 5)
                cv2.polylines(out_img, np.int_([pts_right]), False, (255, 0, 0), 5)

                # 중앙 곡률 및 치우침 정도 (Offset) 계산
                mid_point_x = (left_fitx[-1] + right_fitx[-1]) / 2
                real_offset = mid_point_x - (self.output_w / 2)
                
                # UI 출력 (좌측 차선 기준)
                cv2.putText(out_img, f"Curve(a): {left_fit[0]:.5f}", (ui_x + 15, ui_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(out_img, f"Angle(b): {left_fit[1]:.3f}", (ui_x + 15, ui_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(out_img, f"Offset : {real_offset:.1f} px", (ui_x + 15, ui_y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(out_img, "Lane Tracking Failed", (ui_x + 30, ui_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            # 픽셀 시각화
            out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [0, 0, 255] # 좌측 빨강
            out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [255, 0, 0] # 우측 파랑

            # 상단 UI 및 MAX FIT LIMIT
            cv2.line(out_img, (0, fit_limit_y), (self.output_w, fit_limit_y), (0, 0, 255), 2) 
            cv2.putText(out_img, "MAX FIT LIMIT", (20, fit_limit_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.rectangle(out_img, (0, 0), (self.output_w, 60), (20, 20, 20), -1)

            dt = time.time() - self.prev_time
            self.prev_time = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1/dt if dt>0 else 0)

            cv2.putText(out_img, f"FPS: {self.fps:.1f}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)
            cv2.putText(out_img, f"L_Pts:{len(left_lane_inds)} R_Pts:{len(right_lane_inds)}", (200, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 1)
            cv2.putText(out_img, "LIDAR OFF (CAM MODE)", (self.output_w//2-150, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (150, 150, 150), 1)
            cv2.putText(out_img, "Click lane to auto-pick color", (self.output_w - 380, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1)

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