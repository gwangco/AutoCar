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
        
        # 1. QoS 설정 (렉 방지를 위해 Best Effort 유지)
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
        
        # 2. 카메라 설정
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013*sw, 0.0, 286.071*sw], [0.0, 527.673*sh, 253.892*sh], [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])
        
        self.src_pts = np.float32([[243, 313], [670, 298], [890, 533], [60, 539]])
        self.dst_pts = np.float32([[250, 0], [710, 0], [710, 540], [250, 540]])
        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)
        self.cm_per_px = 30.0 / (710 - 250)

        # 3. 라이다 설정
        self.ROI_FRONT = 0.50
        self.ROI_SIDE  = 0.20
        self.LIDAR_ROTATION = np.pi
        self.lidar_scale = 500
        
        # 4. 화면 설정 (전체화면 및 리사이즈 지원)
        self.img_size = 540
        self.lidar_view = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.lidar_center = (self.img_size // 2, self.img_size // 2 + 100)
        
        self.win_name = "AI Driver Dashboard (Resizable)"
        
        # [핵심] WINDOW_NORMAL 플래그를 써야 마우스로 창 크기 조절이 가능합니다.
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        
        # 초기 창 크기 설정 (너무 크지 않게 적당히 시작)
        cv2.resizeWindow(self.win_name, 1280, 500)
        
        self.is_fullscreen = False
        self.is_processing = False
        self.prev_time = time.time()

        print("=== 조작 방법 ===")
        print("[F] 키: 전체화면 켜기/끄기")
        print("[Q] 키: 종료")
        print("마우스로 창 테두리를 드래그하여 크기를 조절하세요.")

    def lidar_callback(self, msg):
        """라이다 데이터 처리"""
        self.lidar_view.fill(0)
        
        ranges = np.array(msg.ranges)
        # ranges = ranges[::2] # 성능이 부족하면 주석 해제하여 데이터 절반만 사용
        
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

        mask_u = (u_pts >= 0) & (u_pts < self.img_size)
        mask_v = (v_pts >= 0) & (v_pts < self.img_size)
        valid_pts = mask_u & mask_v
        
       

        u_valid, v_valid = u_pts[valid_pts], v_pts[valid_pts]
        x_valid, y_valid = x_pts[valid_pts], y_pts[valid_pts]

        for i in range(len(u_valid)):
            u, v, x, y = u_valid[i], v_valid[i], x_valid[i], y_valid[i]
            if 0 < x < self.ROI_FRONT and abs(y) < self.ROI_SIDE:
                detected = True
                if x < min_dist: min_dist = x
                # [수정됨] 장애물 감지 시: 반지름 5, 빨간색, 내부 채움
                cv2.circle(self.lidar_view, (u, v), 5, (0, 0, 255), -1)
            else:
                # [수정됨] 일반 점: 반지름 3, 초록색, 내부 채움
                cv2.circle(self.lidar_view, (u, v), 3, (0, 255, 0), -1)

        bx = int(self.ROI_SIDE * self.lidar_scale)
        by = int(self.ROI_FRONT * self.lidar_scale)
        color = (0, 0, 255) if detected else (255, 255, 0)
        cv2.rectangle(self.lidar_view, (cx - bx, cy - by), (cx + bx, cy), color, 2)

        status_text = f"STOP! {min_dist*100:.1f}cm" if detected else "SAFE ZONE"
        cv2.putText(self.lidar_view, status_text, (cx-80, cy+50), 1, 1.2, color, 2)
        cv2.circle(self.lidar_view, (cx, cy), 8, (255, 255, 255), -1)

    def cam_callback(self, data):
        if self.is_processing: return
        self.is_processing = True

        try:
            np_arr = np.frombuffer(data.data, np.uint8)
            raw = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if raw is None: return

            gpu_frame = cv2.UMat(raw)
            h, w = raw.shape[:2]

            new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
            undist = cv2.undistort(gpu_frame, self.K, self.D, None, new_K)
            bev = cv2.warpPerspective(undist, self.M, (w, h))

            hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
            mask = cv2.inRange(hls, np.array([0, 160, 0]), np.array([180, 255, 255]))
            
            mask_np = mask.get()
            hist = np.sum(mask_np[int(h*0.7):, :], axis=0)
            mid = len(hist) // 2
            l_x = np.argmax(hist[:mid])
            r_x = np.argmax(hist[mid:]) + mid
            lane_center = (l_x + r_x) / 2
            error_cm = (lane_center - w/2) * self.cm_per_px

            bev_disp = bev.get()
            cv2.line(bev_disp, (int(lane_center), 0), (int(lane_center), h), (0, 255, 0), 3)
            
            fps = 1 / (time.time() - self.prev_time)
            self.prev_time = time.time()
            
            cv2.putText(bev_disp, f"FPS: {fps:.1f}", (20, 40), 1, 1.2, (255, 255, 255), 1)
            cv2.putText(bev_disp, f"ERR: {error_cm:+.1f}cm", (20, 80), 1, 1.5, (0, 255, 0), 2)
            cv2.putText(bev_disp, "[F]: Fullscreen", (20, 120), 1, 1.0, (255, 255, 0), 1)

            # 화면 합치기
            combined = cv2.hconcat([bev_disp, self.lidar_view])
            
            # [수정됨] 강제 리사이징(fx=0.6)을 제거하고 원본 비율로 보냄
            # 창 크기 조절은 사용자의 마우스 조작(WINDOW_NORMAL)에 맡깁니다.
            cv2.imshow(self.win_name, combined)
            
            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                rclpy.shutdown()
                
            elif key == ord('f'):
                # 전체화면 토글 로직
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