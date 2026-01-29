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
            CompressedImage, 'image_raw/compressed', self.listener_callback, 10)
        
        # 1. 카메라 캘리브레이션 데이터 (기존 유지)
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013035*sw, 0.0, 286.071982*sw],
                           [0.0, 527.673641*sh, 253.892248*sh],
                           [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        # 2. [업데이트] 클릭하신 좌표 기반 BEV 설정
        # 순서: [좌상, 우상, 우하, 좌하]
        self.src_pts = np.float32([
            [243, 313], [670, 298], [890, 533], [60, 539]
        ])
        
        # 변환 후 보여질 영역 (정사각형 가이드)
        # 960x540 해상도에서 중앙에 직사각형이 오도록 배치
        self.dst_pts = np.float32([
            [200, 0], [760, 0], [760, 540], [200, 540]
        ])

        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)

        self.win_name = "AI Race Analysis - Optimized BEV"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        self.prev_time = time.time()

    def listener_callback(self, data):
        # 이미지 디코딩
        np_arr = np.frombuffer(data.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return
        h, w = frame.shape[:2]

        # 1. 왜곡 보정 및 버드뷰 변환
        new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
        undist = cv2.undistort(frame, self.K, self.D, None, new_K)
        bev = cv2.warpPerspective(undist, self.M, (w, h))

        # 2. 버드뷰 상에서 차선 인식 처리
        hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
        # 흰색 차선 추출 (L 채널 강조)
        white_mask = cv2.inRange(hls, np.array([0, 160, 0]), np.array([180, 255, 255]))
        
        # Hough 변환으로 직선 검출
        edges = cv2.Canny(white_mask, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 20, minLineLength=30, maxLineGap=100)

        # 3. 데이터 분석 및 시각화
        display = undist.copy()
        bev_display = bev.copy()
        
        # 원본 영상에 BEV 영역 표시
        cv2.polylines(display, [self.src_pts.astype(np.int32)], True, (0, 255, 0), 2)

        # BEV 상에서 인식된 선 그리기
        lane_center = w // 2
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(bev_display, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # 우측 상단 PIP: 버드뷰 화면
        mini_bev = cv2.resize(bev_display, (w//4, h//4))
        display[20:20+h//4, w-w//4-20 : w-20] = mini_bev
        cv2.rectangle(display, (w-w//4-20, 20), (w-20, 20+h//4), (0, 255, 255), 2)

        # 4. 상태 대시보드
        fps = 1 / (time.time() - self.prev_time)
        self.prev_time = time.time()
        
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (300, 130), (0, 0, 0), -1)
        display = cv2.addWeighted(overlay, 0.4, display, 0.6, 0)

        cv2.putText(display, f"FPS: {fps:.1f}", (20, 40), 1, 1.2, (255, 255, 255), 1)
        cv2.putText(display, "BEV MAPPING: READY", (20, 80), 1, 1.2, (0, 255, 0), 1)
        cv2.putText(display, f"TARGET: {lane_center}", (20, 110), 1, 1.0, (0, 255, 255), 1)

        cv2.imshow(self.win_name, display)
        if cv2.waitKey(1) & 0xFF == ord('q'): rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()