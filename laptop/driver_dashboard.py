import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np
import time

class DriverDashboard(Node):
    def __init__(self):
        super().__init__('driver_dashboard')
        
        # 1. QoS 설정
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
        
        # 2. 카메라 파라미터
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013*sw, 0.0, 286.071*sw], [0.0, 527.673*sh, 253.892*sh], [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])
        
        # [핵심 수정] 검은 여백 제거를 위해 Destination을 화면 전체 크기로 확장
        # 960x540 해상도 전체를 사용합니다.
        self.output_w = 960
        self.output_h = 540
        self.dst_pts = np.float32([
            [0, 0],                 # 좌상단 (0, 0)
            [self.output_w, 0],     # 우상단 (꽉 채움)
            [self.output_w, self.output_h], # 우하단
            [0, self.output_h]      # 좌하단
        ])
        
        # 화면이 넓어졌으므로 cm/px 비율도 다시 계산 (전체 폭 30cm 가정 시)
        # 실제 도로 폭에 맞춰 30.0 부분을 조절하세요.
        self.cm_per_px = 30.0 / self.output_w 

        # 3. 라이다 설정
        self.ROI_FRONT = 0.50
        self.ROI_SIDE  = 0.20
        self.LIDAR_ROTATION = np.pi
        self.lidar_scale = 500
        
        # 라이다 뷰 (PiP용)
        self.lidar_size = 540
        self.lidar_view = np.zeros((self.lidar_size, self.lidar_size, 3), dtype=np.uint8)
        self.lidar_center = (self.lidar_size // 2, self.lidar_size // 2 + 100)
        
        # 4. 윈도우 설정
        self.win_name = "Full Screen Dashboard"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        
        # 초기 창 크기를 영상 비율(16:9)에 맞춰 설정
        cv2.resizeWindow(self.win_name, 1280, 720)
        
        self.init_trackbars()
        
        self.is_processing = False
        self.prev_time = time.time()
        self.is_fullscreen = False

    def init_trackbars(self):
        # 트랙바 초기값 (공유해주신 사진 기준)
        cv2.createTrackbar("Top Width", self.win_name, 600, 800, self.nothing)
        cv2.createTrackbar("Btm Width", self.win_name, 471, 800, self.nothing)
        cv2.createTrackbar("Top Y",     self.win_name, 268, 540, self.nothing)
        cv2.createTrackbar("Btm Y",     self.win_name, 539, 540, self.nothing)

    def nothing(self, x): pass

    def lidar_callback(self, msg):
        self.lidar_view.fill(0)
        
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        valid = (ranges > 0.05) & (ranges < 2.0) & (np.isfinite(ranges))
        r = ranges[valid]
        theta = angles[valid] + self.LIDAR_ROTATION
        
        x_pts = r * np.cos(theta)
        y_pts = r * np.sin(theta)

        cx, cy = self.lidar_center
        detected = False
        min_dist = 99.0

        u_pts = cx - (y_pts * self.lidar_scale).astype(int)
        v_pts = cy - (x_pts * self.lidar_scale).astype(int)

        mask_u = (u_pts >= 0) & (u_pts < self.lidar_size)
        mask_v = (v_pts >= 0) & (v_pts < self.lidar_size)
        valid_pts = mask_u & mask_v
        
        u_valid, v_valid = u_pts[valid_pts], v_pts[valid_pts]
        x_valid, y_valid = x_pts[valid_pts], y_pts[valid_pts]

        for i in range(len(u_valid)):
            u, v, x, y = u_valid[i], v_valid[i], x_valid[i], y_valid[i]
            if 0 < x < self.ROI_FRONT and abs(y) < self.ROI_SIDE:
                detected = True
                if x < min_dist: min_dist = x
                cv2.circle(self.lidar_view, (u, v), 5, (0, 0, 255), -1)
            else:
                cv2.circle(self.lidar_view, (u, v), 3, (0, 255, 0), -1)

        bx = int(self.ROI_SIDE * self.lidar_scale)
        by = int(self.ROI_FRONT * self.lidar_scale)
        color = (0, 0, 255) if detected else (255, 255, 0)
        cv2.rectangle(self.lidar_view, (cx - bx, cy - by), (cx + bx, cy), color, 2)
        
        if detected:
            cv2.putText(self.lidar_view, "STOP!", (cx-60, cy+50), 1, 1.5, color, 3)
        
        cv2.circle(self.lidar_view, (cx, cy), 10, (255, 255, 255), -1)

    def cam_callback(self, data):
        if self.is_processing: return
        self.is_processing = True

        try:
            np_arr = np.frombuffer(data.data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None: return

            h, w = raw.shape[:2]
            cx = w // 2

            # 트랙바 값 읽기
            w_top = cv2.getTrackbarPos("Top Width", self.win_name)
            w_btm = cv2.getTrackbarPos("Btm Width", self.win_name)
            y_top = cv2.getTrackbarPos("Top Y",     self.win_name)
            y_btm = cv2.getTrackbarPos("Btm Y",     self.win_name)

            src_pts = np.float32([
                [cx - w_top, y_top], [cx + w_top, y_top], 
                [cx + w_btm, y_btm], [cx - w_btm, y_btm]
            ])
            
            # [변환 행렬] src_pts 영역을 dst_pts(화면 전체)로 늘립니다.
            M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)

            gpu_frame = cv2.UMat(raw)
            new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
            undist = cv2.undistort(gpu_frame, self.K, self.D, None, new_K)
            
            # 화면 전체(self.output_w, self.output_h)로 워핑
            bev = cv2.warpPerspective(undist, M, (self.output_w, self.output_h))

            # 차선 인식 로직
            hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
            mask = cv2.inRange(hls, np.array([0, 160, 0]), np.array([180, 255, 255]))
            mask_np = mask.get()
            hist = np.sum(mask_np[int(h*0.7):, :], axis=0)
            mid = len(hist) // 2
            l_x = np.argmax(hist[:mid])
            r_x = np.argmax(hist[mid:]) + mid
            lane_center = (l_x + r_x) / 2
            
            # 오차 계산 (화면 중심 기준)
            error_cm = (lane_center - self.output_w/2) * self.cm_per_px

            # 결과 그리기
            final_view = bev.get()
            cv2.line(final_view, (int(lane_center), 0), (int(lane_center), h), (0, 255, 0), 5) # 차선 더 굵게

            # PiP (우측 하단)
            pip_h = int(h * 0.35)
            pip_w = pip_h
            lidar_small = cv2.resize(self.lidar_view, (pip_w, pip_h))
            cv2.rectangle(lidar_small, (0,0), (pip_w-1, pip_h-1), (255,255,255), 2)
            
            y_start = h - pip_h - 20
            x_start = w - pip_w - 20
            if x_start > 0 and y_start > 0:
                final_view[y_start:y_start+pip_h, x_start:x_start+pip_w] = lidar_small

            # 텍스트 정보
            fps = 1 / (time.time() - self.prev_time)
            self.prev_time = time.time()
            cv2.putText(final_view, f"FPS: {fps:.1f}", (30, 50), 1, 1.5, (255, 255, 255), 2)
            cv2.putText(final_view, f"ERR: {error_cm:+.1f}cm", (30, 100), 1, 2.0, (0, 255, 0), 3)

            cv2.imshow(self.win_name, final_view)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): rclpy.shutdown()
            elif key == ord('f'):
                self.is_fullscreen = not self.is_fullscreen
                if self.is_fullscreen:
                    cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    
        finally:
            self.is_processing = False

def main(args=None):
    rclpy.init(args=args)
    node = DriverDashboard()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()