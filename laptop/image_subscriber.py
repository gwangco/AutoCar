import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np
import time

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector_node')
        
        self.subscription = self.create_subscription(
            CompressedImage, 
            'image_raw/compressed', 
            self.listener_callback, 
            10
        )
        
        # 1. 카메라 캘리브레이션 데이터
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013035*sw, 0.0, 286.071982*sw],
                           [0.0, 527.673641*sh, 253.892248*sh],
                           [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        # 2. 윈도우 설정 (전체 화면 적용)
        self.win_name = "BEV Calibration Tool (Full Screen)"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        self.init_trackbars()
        self.prev_time = time.time()
        self.is_fullscreen = True

        print("=== Lane Detector Started (Full Screen) ===")
        print("Tip: 트랙바를 조절해 오른쪽 화면의 차선을 11자(직선)로 만드세요.")
        print("Tip: 'f' 키를 누르면 전체화면/창모드 전환이 가능합니다.")
        print("Tip: 's' 키를 누르면 좌표가 저장됩니다.")

    def init_trackbars(self):
        """BEV 변환 좌표 튜닝을 위한 트랙바 생성"""
        # 초기값 설정
        cv2.createTrackbar("Top Width", self.win_name, 230, 600, self.nothing)   
        cv2.createTrackbar("Btm Width", self.win_name, 450, 600, self.nothing)   
        cv2.createTrackbar("Top Y", self.win_name, 298, 540, self.nothing)       
        cv2.createTrackbar("Btm Y", self.win_name, 539, 540, self.nothing)       
        cv2.createTrackbar("Show Lane", self.win_name, 1, 1, self.nothing)       

    def nothing(self, x):
        pass

    def listener_callback(self, data):
        # 1. 이미지 디코딩
        np_arr = np.frombuffer(data.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return
        
        h, w = frame.shape[:2]

        # 2. 왜곡 보정
        new_K, roi = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
        undist = cv2.undistort(frame, self.K, self.D, None, new_K)

        # 3. 트랙바 값 읽기
        w_top = cv2.getTrackbarPos("Top Width", self.win_name)
        w_btm = cv2.getTrackbarPos("Btm Width", self.win_name)
        y_top = cv2.getTrackbarPos("Top Y", self.win_name)
        y_btm = cv2.getTrackbarPos("Btm Y", self.win_name)
        show_lane = cv2.getTrackbarPos("Show Lane", self.win_name)

        # 4. 좌표 계산
        cx = w // 2 
        
        # Source Points
        src_pts = np.float32([
            [cx - w_top, y_top], 
            [cx + w_top, y_top], 
            [cx + w_btm, y_btm], 
            [cx - w_btm, y_btm]
        ])

        # Destination Points (여백 설정)
        margin_x = 300 
        dst_pts = np.float32([
            [margin_x, 0], 
            [w - margin_x, 0], 
            [w - margin_x, h], 
            [margin_x, h]
        ])

        # 5. 투시 변환 (BEV)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        bev = cv2.warpPerspective(undist, M, (w, h))

        # 6. 시각화 
        display_left = undist.copy()
        display_right = bev.copy()

        # 왼쪽 화면: 영역 표시
        pts_int = src_pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(display_left, [pts_int], True, (0, 255, 0), 2)
        for pt in src_pts:
            cv2.circle(display_left, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)

        # 오른쪽 화면: 차선 인식 확인
        if show_lane:
            hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
            mask = cv2.inRange(hls, np.array([0, 180, 0]), np.array([180, 255, 255]))
            edges = cv2.Canny(mask, 100, 200)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=20, maxLineGap=100)
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    cv2.line(display_right, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # 7. 화면 합치기 (전체화면용)
        # 이미지를 줄이지 않고(scale=1.0) 원본 크기 그대로 붙여서 크게 봅니다.
        # 만약 화면 밖으로 나가면 scale 값을 0.8 정도로 줄이세요.
        scale = 1.0 
        if scale != 1.0:
            h_r = int(h * scale)
            w_r = int(w * scale)
            img_L = cv2.resize(display_left, (w_r, h_r))
            img_R = cv2.resize(display_right, (w_r, h_r))
        else:
            img_L = display_left
            img_R = display_right
        
        concat = cv2.hconcat([img_L, img_R])

        # 정보 텍스트
        fps = 1 / (time.time() - self.prev_time)
        self.prev_time = time.time()
        cv2.putText(concat, f"FPS: {fps:.1f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        cv2.putText(concat, "[f]: Toggle Fullscreen | [s]: Save Coords", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow(self.win_name, concat)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            rclpy.shutdown()
        elif key == ord('s'):
            print("\n" + "="*40)
            print("[좌표 저장됨!]")
            print(f"Top Width: {w_top}, Btm Width: {w_btm}")
            print(f"Top Y: {y_top}, Btm Y: {y_btm}")
            print("-" * 40)
            print(f"src_pts = np.float32([\n  [{cx - w_top}, {y_top}],\n  [{cx + w_top}, {y_top}],\n  [{cx + w_btm}, {y_btm}],\n  [{cx - w_btm}, {y_btm}]\n])")
            print("=" * 40 + "\n")
        elif key == ord('f'):
            # 전체화면 토글 기능
            self.is_fullscreen = not self.is_fullscreen
            if self.is_fullscreen:
                cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()