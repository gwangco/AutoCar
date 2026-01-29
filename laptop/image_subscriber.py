import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np
import time

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector_node')
        
        # 1. GPU(OpenCL) 가속 활성화 (잭슨 오린 나노 성능 최적화)
        try:
            cv2.ocl.setUseOpenCL(True)
            print(f"OpenCL (GPU) Active: {cv2.ocl.useOpenCL()}")
        except Exception as e:
            print(f"OpenCL Error: {e}")

        self.subscription = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.listener_callback, 10)
        
        # 2. 카메라 캘리브레이션 데이터 (고정)
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013035*sw, 0.0, 286.071982*sw],
                           [0.0, 527.673641*sh, 253.892248*sh],
                           [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        # 3. 실제 매트 크기 정보 (Ground Truth)
        self.MAT_WIDTH_CM = 192.0
        self.MAT_HEIGHT_CM = 124.0

        # 4. 윈도우 설정
        self.win_name = "Final Autonomous System"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        # 마우스 측정 기능 (디버깅용)
        cv2.setMouseCallback(self.win_name, self.mouse_callback)
        self.clicked_point = None 
        
        # 초기 설정 적용
        self.init_trackbars()
        self.prev_time = time.time()
        
        self.img_w = 0 
        self.img_h = 0

    def init_trackbars(self):
        """
        [최종 캘리브레이션 값 적용 완료]
        사용자가 측정한 최종 값을 기본값으로 설정함.
        이제 실행 시 조절 불필요.
        """
        # BEV 변환 좌표
        cv2.createTrackbar("Top Width", self.win_name, 600, 700, self.nothing)   
        cv2.createTrackbar("Btm Width", self.win_name, 471, 700, self.nothing)   
        cv2.createTrackbar("Top Y", self.win_name, 268, 540, self.nothing)       
        cv2.createTrackbar("Btm Y", self.win_name, 540, 540, self.nothing)
        
        # 스케일 팩터 (1.32배 -> 트랙바 값 132)
        cv2.createTrackbar("Scale Tuner", self.win_name, 132, 200, self.nothing)
        
        # 차선 인식 감도 (조명에 따라 미세 조정 가능)
        cv2.createTrackbar("Light Sens.", self.win_name, 200, 255, self.nothing) 

    def nothing(self, x):
        pass

    def mouse_callback(self, event, x, y, flags, param):
        """마우스 클릭 시 해당 지점의 거리(cm) 측정"""
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.img_w > 0 and x > self.img_w:
                self.clicked_point = (x - self.img_w, y)

    def listener_callback(self, data):
        # 1. 이미지 디코딩
        np_arr = np.frombuffer(data.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return
        h, w = frame.shape[:2]
        self.img_w, self.img_h = w, h

        # 2. 왜곡 보정 (Undistort)
        new_K, roi = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
        undist = cv2.undistort(frame, self.K, self.D, None, new_K)

        # 3. 파라미터 읽기 (기본값이 이미 최적값으로 설정됨)
        w_top = cv2.getTrackbarPos("Top Width", self.win_name)
        w_btm = cv2.getTrackbarPos("Btm Width", self.win_name)
        y_top = cv2.getTrackbarPos("Top Y", self.win_name)
        y_btm = cv2.getTrackbarPos("Btm Y", self.win_name)
        scale_factor = cv2.getTrackbarPos("Scale Tuner", self.win_name) / 100.0
        light_thresh = cv2.getTrackbarPos("Light Sens.", self.win_name)
        if scale_factor == 0: scale_factor = 1.0

        # 4. BEV 변환 (Perspective Transform)
        cx = w // 2 
        src_pts = np.float32([
            [cx - w_top, y_top], [cx + w_top, y_top], 
            [cx + w_btm, y_btm], [cx - w_btm, y_btm]
        ])

        margin_x = 100
        dst_w = w - (margin_x * 2)
        # 매트 비율(192:124) 유지
        dst_h = int(dst_w * (self.MAT_HEIGHT_CM / self.MAT_WIDTH_CM))
        start_y = h - 50
        
        dst_pts = np.float32([
            [margin_x, start_y - dst_h], [w - margin_x, start_y - dst_h],
            [w - margin_x, start_y], [margin_x, start_y]
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        bev = cv2.warpPerspective(undist, M, (w, h))

        # [핵심] 픽셀 -> cm 변환 계수 (최종 보정됨)
        # Final 1 PX = 약 0.33347 cm
        final_cm_per_pixel = (self.MAT_WIDTH_CM / dst_w) * scale_factor

        # 5. 차선 인식 (Lane Detection)
        hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
        mask = cv2.inRange(hls, np.array([0, light_thresh, 0]), np.array([180, 255, 255]))
        edges = cv2.Canny(mask, 100, 200)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=20, maxLineGap=100)

        bev_display = bev.copy()
        left_lines_x, right_lines_x = [], []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if abs(x2 - x1) < abs(y2 - y1): # 수직에 가까운 선만 추출
                    cv2.line(bev_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    if x1 < w // 2: left_lines_x.append(x1)
                    else: right_lines_x.append(x1)

        # 6. 주행 오차(Error) 계산
        # 차선 중앙 vs 차량 중앙(화면 중심)
        lane_center_x = w // 2
        valid_lane = False
        
        if left_lines_x and right_lines_x:
            l_avg = int(np.mean(left_lines_x))
            r_avg = int(np.mean(right_lines_x))
            lane_center_x = (l_avg + r_avg) // 2
            valid_lane = True
        elif left_lines_x:
            lane_center_x = int(np.mean(left_lines_x)) + 250 # 차폭 절반 가정
        elif right_lines_x:
            lane_center_x = int(np.mean(right_lines_x)) - 250

        car_center_x = w // 2
        error_pixel = lane_center_x - car_center_x
        
        # [최종 결과] 조향 제어에 사용할 값 (단위: cm)
        error_cm = error_pixel * final_cm_per_pixel

        # 7. 시각화 (Visualization)
        # (A) 차량 중심선 & 목표점
        cv2.line(bev_display, (car_center_x, 0), (car_center_x, h), (255, 255, 255), 1) # 내 차
        cv2.circle(bev_display, (lane_center_x, h//2), 10, (255, 0, 255), -1)           # 목표

        # (B) 그리드 라인 (50cm 간격)
        if final_cm_per_pixel > 0:
            px_50cm = int(50 / final_cm_per_pixel)
            for i in range(1, 6):
                y_pos = start_y - (i * px_50cm)
                if y_pos > 0:
                    cv2.line(bev_display, (margin_x, y_pos), (w - margin_x, y_pos), (100, 100, 100), 1)

        # (C) 마우스 클릭 측정 표시 (검증용)
        if self.clicked_point:
            cx_pt, cy_pt = self.clicked_point
            dist_fwd = (start_y - cy_pt) * final_cm_per_pixel
            if dist_fwd < 0: dist_fwd = (h - cy_pt) * final_cm_per_pixel
            
            cv2.drawMarker(bev_display, (cx_pt, cy_pt), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(bev_display, f"{dist_fwd:.1f}cm", (cx_pt+10, cy_pt-10), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)

        # 8. 화면 병합 및 정보 출력
        display_left = undist.copy()
        # 원본에 ROI 박스 표시 (초록색)
        cv2.polylines(display_left, [src_pts.astype(np.int32)], True, (0, 255, 0), 2)
        
        concat = cv2.hconcat([display_left, bev_display])
        
        # 상단 정보바
        cv2.rectangle(concat, (0, 0), (w*2, 80), (0, 0, 0), -1)
        
        # 상태 메시지
        status_color = (0, 255, 0) if abs(error_cm) < 15 else (0, 0, 255)
        msg = f"STEER ERROR: {error_cm:.1f} cm" if valid_lane else "SEARCHING LANE..."
        
        cv2.putText(concat, msg, (30, 55), cv2.FONT_HERSHEY_DUPLEX, 1.3, status_color, 2)
        cv2.putText(concat, f"1PX={final_cm_per_pixel:.3f}cm", (550, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)

        cv2.imshow(self.win_name, concat)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()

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