import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np
import time

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector_node')
        
        # QOS 처리를 위해 필요시 qos_profile 추가 가능, 기본은 10
        self.subscription = self.create_subscription(
            CompressedImage, 
            'image_raw/compressed', 
            self.listener_callback, 
            10
        )
        
        # 1. 카메라 캘리브레이션 데이터 (기존 데이터 유지)
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013035*sw, 0.0, 286.071982*sw],
                           [0.0, 527.673641*sh, 253.892248*sh],
                           [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        # 2. 윈도우 및 트랙바 설정
        self.win_name = "BEV Calibration Tool"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        
        self.init_trackbars()
        self.prev_time = time.time()

        print("=== Lane Detector Started ===")
        print("Tip: 트랙바를 조절해 오른쪽 화면의 차선을 11자(직선)로 만드세요.")
        print("Tip: 튜닝이 끝나면 's' 키를 눌러 좌표를 저장하세요.")

    def init_trackbars(self):
        """BEV 변환 좌표 튜닝을 위한 트랙바 생성"""
        # 초기값은 대략적인 값으로 설정 (환경에 맞춰 조절 필요)
        # Top Width: 사다리꼴 윗변 너비 (중앙 기준)
        cv2.createTrackbar("Top Width", self.win_name, 230, 600, self.nothing)   
        # Btm Width: 사다리꼴 아랫변 너비 (중앙 기준)
        cv2.createTrackbar("Btm Width", self.win_name, 450, 600, self.nothing)   
        # Top Y: 위쪽 자르는 위치 (멀리 보이는 곳)
        cv2.createTrackbar("Top Y", self.win_name, 298, 540, self.nothing)       
        # Btm Y: 아래쪽 자르는 위치 (차 바로 앞)
        cv2.createTrackbar("Btm Y", self.win_name, 539, 540, self.nothing)       
        # Show Lane: 차선 인식 시각화 ON/OFF
        cv2.createTrackbar("Show Lane", self.win_name, 1, 1, self.nothing)       

    def nothing(self, x):
        pass

    def listener_callback(self, data):
        # 1. 이미지 디코딩
        np_arr = np.frombuffer(data.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return
        
        h, w = frame.shape[:2]

        # 2. 왜곡 보정 (Undistort)
        new_K, roi = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
        undist = cv2.undistort(frame, self.K, self.D, None, new_K)

        # 3. 트랙바 값 읽기 (실시간)
        w_top = cv2.getTrackbarPos("Top Width", self.win_name)
        w_btm = cv2.getTrackbarPos("Btm Width", self.win_name)
        y_top = cv2.getTrackbarPos("Top Y", self.win_name)
        y_btm = cv2.getTrackbarPos("Btm Y", self.win_name)
        show_lane = cv2.getTrackbarPos("Show Lane", self.win_name)

        # 4. 좌표 계산 (카메라가 중앙에 있다고 가정하고 대칭으로 잡음)
        cx = w // 2 # 이미지 중심 X좌표
        
        # Source Points: 입력 이미지에서 뜯어낼 사다리꼴 영역
        # [좌상, 우상, 우하, 좌하]
        src_pts = np.float32([
            [cx - w_top, y_top], 
            [cx + w_top, y_top], 
            [cx + w_btm, y_btm], 
            [cx - w_btm, y_btm]
        ])

        # Destination Points: 결과 이미지에서 매핑될 직사각형 영역
        # 화면 양옆에 여백(300px)을 두고 중앙에 11자로 펴지도록 설정
        margin_x = 300 
        dst_pts = np.float32([
            [margin_x, 0], 
            [w - margin_x, 0], 
            [w - margin_x, h], 
            [margin_x, h]
        ])

        # 5. 투시 변환 (BEV 생성)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        bev = cv2.warpPerspective(undist, M, (w, h))

        # 6. 시각화 
        display_left = undist.copy()
        display_right = bev.copy()

        # [왼쪽 화면] 뜯어내는 영역 표시 (초록색 박스)
        pts_int = src_pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(display_left, [pts_int], True, (0, 255, 0), 2)
        
        # 모서리 점 표시 (빨간 점)
        for pt in src_pts:
            cv2.circle(display_left, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)

        # [오른쪽 화면] 차선 인식 확인 (Hough 변환)
        if show_lane:
            hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
            # 흰색 필터링 (조명에 따라 임계값 조절 필요)
            mask = cv2.inRange(hls, np.array([0, 180, 0]), np.array([180, 255, 255]))
            edges = cv2.Canny(mask, 100, 200)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=20, maxLineGap=100)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    # 인식된 선은 초록색으로 그리기
                    cv2.line(display_right, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # 7. 화면 합치기 (Side by Side)
        # 화면이 너무 크면 보기 불편하므로 0.7배 축소
        scale = 0.7
        h_r = int(h * scale)
        w_r = int(w * scale)
        
        img_L = cv2.resize(display_left, (w_r, h_r))
        img_R = cv2.resize(display_right, (w_r, h_r))
        
        # 가로로 붙이기 (왼쪽: 원본 / 오른쪽: BEV)
        # [수정됨] np.hconcat -> cv2.hconcat
        concat = cv2.hconcat([img_L, img_R])

        # FPS 표시
        fps = 1 / (time.time() - self.prev_time)
        self.prev_time = time.time()
        cv2.putText(concat, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(concat, "Left: Source ROI / Right: BEV Result", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow(self.win_name, concat)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            rclpy.shutdown()
        elif key == ord('s'):
            # 현재 설정된 좌표값 출력 (이 값을 복사해서 나중에 고정값으로 사용)
            print("\n" + "="*40)
            print("[현재 좌표 설정 저장됨!]")
            print(f"Top Width: {w_top}, Btm Width: {w_btm}")
            print(f"Top Y: {y_top}, Btm Y: {y_btm}")
            print("-" * 40)
            print(f"src_pts = np.float32([\n  [{cx - w_top}, {y_top}],\n  [{cx + w_top}, {y_top}],\n  [{cx + w_btm}, {y_btm}],\n  [{cx - w_btm}, {y_btm}]\n])")
            print("=" * 40 + "\n")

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