import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np
import time

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector_node')
        
        # 1. GPU 가속 시도
        try:
            cv2.ocl.setUseOpenCL(True)
        except: pass

        self.subscription = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.listener_callback, 10)
        
        # 2. 카메라 데이터
        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013035*sw, 0.0, 286.071982*sw],
                           [0.0, 527.673641*sh, 253.892248*sh],
                           [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        # 3. 매트 크기 (참조용)
        self.MAT_WIDTH_CM = 192.0
        self.MAT_HEIGHT_CM = 124.0

        # 4. UI 설정
        self.win_name = "Distance Calibrator"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        cv2.setMouseCallback(self.win_name, self.mouse_callback)
        self.clicked_point = None 
        
        self.init_trackbars()
        self.prev_time = time.time()
        self.cm_per_pixel_x = 0.0
        
        self.img_w = 0 
        self.img_h = 0

    def init_trackbars(self):
        # [기존 설정 유지] 사진 image_263397.jpg의 값 적용
        cv2.createTrackbar("Top Width", self.win_name, 600, 700, self.nothing)   
        cv2.createTrackbar("Btm Width", self.win_name, 464, 700, self.nothing)   
        cv2.createTrackbar("Top Y", self.win_name, 317, 540, self.nothing)       
        cv2.createTrackbar("Btm Y", self.win_name, 540, 540, self.nothing)
        
        # [신규 기능] 거리 오차 보정용 튜너 (기본값 100 = 1.0배)
        # 60cm가 80cm로 나오면 이 값을 줄여서 맞추면 됨
        cv2.createTrackbar("Scale Tuner", self.win_name, 75, 200, self.nothing) 

    def nothing(self, x):
        pass

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.img_w > 0 and x > self.img_w:
                self.clicked_point = (x - self.img_w, y)

    def listener_callback(self, data):
        np_arr = np.frombuffer(data.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return
        h, w = frame.shape[:2]
        self.img_w, self.img_h = w, h

        # 1. 왜곡 보정
        new_K, roi = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), 0)
        undist = cv2.undistort(frame, self.K, self.D, None, new_K)

        # 2. 파라미터 읽기
        w_top = cv2.getTrackbarPos("Top Width", self.win_name)
        w_btm = cv2.getTrackbarPos("Btm Width", self.win_name)
        y_top = cv2.getTrackbarPos("Top Y", self.win_name)
        y_btm = cv2.getTrackbarPos("Btm Y", self.win_name)
        
        # [핵심] 스케일 튜너 값 읽기 (0.01 ~ 2.00 배)
        scale_factor = cv2.getTrackbarPos("Scale Tuner", self.win_name) / 100.0
        if scale_factor == 0: scale_factor = 1.0

        # 3. BEV 변환
        cx = w // 2 
        src_pts = np.float32([
            [cx - w_top, y_top], [cx + w_top, y_top], 
            [cx + w_btm, y_btm], [cx - w_btm, y_btm]
        ])

        margin_x = 100
        dst_w = w - (margin_x * 2)
        dst_h = int(dst_w * (self.MAT_HEIGHT_CM / self.MAT_WIDTH_CM))
        start_y = h - 50
        
        dst_pts = np.float32([
            [margin_x, start_y - dst_h], [w - margin_x, start_y - dst_h],
            [w - margin_x, start_y], [margin_x, start_y]
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        bev = cv2.warpPerspective(undist, M, (w, h))

        # 4. cm 변환 비율 계산 (튜너 적용)
        # 가로 비율 기준 * 사용자 보정값
        base_cm_per_pixel = self.MAT_WIDTH_CM / dst_w
        final_cm_per_pixel = base_cm_per_pixel * scale_factor

        # 5. 시각화
        bev_display = bev.copy()
        
        # 가이드 박스
        guide_box = dst_pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(bev_display, [guide_box], True, (255, 200, 0), 1)
        
        # 그리드 (50cm 간격) - 보정된 값 기준
        if final_cm_per_pixel > 0:
            px_50cm = int(50 / final_cm_per_pixel)
            for i in range(1, 6):
                y_pos = start_y - (i * px_50cm)
                if y_pos > 0:
                    cv2.line(bev_display, (margin_x, y_pos), (w - margin_x, y_pos), (100, 100, 100), 1)
                    cv2.putText(bev_display, f"{i*50}cm", (margin_x-60, y_pos+5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        # 6. [거리 측정 로직]
        if self.clicked_point:
            cx_pt, cy_pt = self.clicked_point
            
            # 거리 계산 공식
            # 전방 거리: (매트시작점Y - 클릭점Y) * 비율
            # start_y(매트 아랫단)가 0cm 기준이라고 가정
            dist_forward = (start_y - cy_pt) * final_cm_per_pixel
            
            # 만약 음수가 나오면(매트보다 뒤), 그냥 화면 맨 아래 기준(h)으로 계산할 수도 있음
            # 여기서는 사용자 요청에 맞춰 start_y를 기준으로 함 (화면상 초록선 위치)
            if dist_forward < 0:
                 dist_forward = (h - cy_pt) * final_cm_per_pixel

            center_x = w // 2
            dist_side = (cx_pt - center_x) * final_cm_per_pixel
            
            # 타겟 그리기
            cv2.drawMarker(bev_display, (cx_pt, cy_pt), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
            
            # 텍스트 박스
            info_text = f"Fwd: {dist_forward:.1f}cm"
            cv2.rectangle(bev_display, (cx_pt + 10, cy_pt - 45), (cx_pt + 280, cy_pt - 5), (0, 0, 0), -1)
            cv2.putText(bev_display, info_text, (cx_pt + 15, cy_pt - 15), 
                       cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)
            
            # [안내 문구] 튜너 조절 가이드
            if abs(dist_forward - 60.0) < 1.0:
                cv2.putText(bev_display, "PERFECT!", (cx_pt + 15, cy_pt + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 7. 화면 병합
        display_left = undist.copy()
        cv2.polylines(display_left, [src_pts.astype(np.int32)], True, (0, 255, 0), 2)
        
        concat = cv2.hconcat([display_left, bev_display])
        
        # 정보창
        cv2.rectangle(concat, (0, 0), (w*2, 80), (0, 0, 0), -1)
        fps = 1 / (time.time() - self.prev_time)
        self.prev_time = time.time()
        
        cv2.putText(concat, f"Scale Factor: {scale_factor:.2f}x", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
        cv2.putText(concat, "Click 60cm Point -> Adjust 'Scale Tuner' until it says 60cm", (400, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        cv2.imshow(self.win_name, concat)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): rclpy.shutdown()
        elif key == ord('s'):
            print("\n" + "="*40)
            print("[CALIBRATION COMPLETED]")
            print(f"Top W: {w_top}, Btm W: {w_btm}")
            print(f"Top Y: {y_top}, Btm Y: {y_btm}")
            print(f"Scale Factor: {scale_factor:.2f}")
            print("-" * 30)
            print(f"Final 1 PX = {final_cm_per_pixel:.5f} cm")
            print("=" * 40 + "\n")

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