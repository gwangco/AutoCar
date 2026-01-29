import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector_node')
        self.subscription = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.listener_callback, 10)
        
        # 960x540 스케일링된 K값
        scale = 960 / 640
        self.K = np.array([[396.013*scale, 0.0, 286.071*scale], 
                           [0.0, 527.673*scale, 253.892*scale], 
                           [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        self.win_name = "AI Autonomous Driving - Clean View"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def region_of_interest(self, img):
        h, w = img.shape[:2]
        mask = np.zeros_like(img)
        # 하단 차선 영역만 집중 (검은 부분이 잘려나갔으므로 ROI를 다시 정렬)
        poly = np.array([[(0, h), (int(w*0.05), int(h*0.45)), (int(w*0.95), int(h*0.45)), (w, h)]])
        cv2.fillPoly(mask, poly, 255)
        return cv2.bitwise_and(img, mask)

    def listener_callback(self, data):
        np_arr = np.frombuffer(data.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None: return
        
        h, w = frame.shape[:2]
        
        # [해결책] alpha=0으로 설정하여 검은 테두리를 모두 잘라내고(Crop) 유효한 영상만 남깁니다.
        new_K, roi = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w,h), 0, (w,h))
        frame = cv2.undistort(frame, self.K, self.D, None, new_K)
        
        display_frame = frame.copy()

        # 차선 인식 처리
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        white_mask = cv2.inRange(hls, np.array([0, 165, 0]), np.array([180, 255, 255]))
        roi_img = self.region_of_interest(white_mask)
        edges = cv2.Canny(roi_img, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=20, maxLineGap=60)

        left_pts, right_pts = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = (y2-y1)/(x2-x1) if x2!=x1 else 999
                if slope < -0.2: # 왼쪽
                    left_pts.extend([x1, x2])
                    cv2.line(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                elif slope > 0.2: # 오른쪽
                    right_pts.extend([x1, x2])
                    cv2.line(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # 좌표 계산
        img_center = w // 2
        l_pos = int(np.mean(left_pts)) if left_pts else None
        r_pos = int(np.mean(right_pts)) if right_pts else None

        if l_pos and r_pos: lane_center, status = (l_pos + r_pos) // 2, "BOTH"
        elif l_pos: lane_center, status = l_pos + 130, "LEFT"
        elif r_pos: lane_center, status = r_pos - 130, "RIGHT"
        else: lane_center, status = img_center, "LOST"

        error = lane_center - img_center

        # 시각화
        cv2.line(display_frame, (img_center, h), (img_center, h-100), (255, 255, 255), 1)
        cv2.circle(display_frame, (lane_center, h-60), 15, (0, 255, 255), -1)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(display_frame, f"Err: {error}px [{status}]", (30, 60), font, 1.2, (0, 255, 0), 3)
        cv2.putText(display_frame, f"L:{l_pos} R:{r_pos} T:{lane_center}", (30, 110), font, 0.8, (255, 255, 255), 2)

        cv2.imshow(self.win_name, display_frame)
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