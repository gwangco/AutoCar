import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import cv2
import numpy as np

class LidarRoiDistance(Node):
    def __init__(self):
        super().__init__('lidar_roi_distance')
        self.subscription = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        
        # 1. 감지 영역 설정 (미터 단위)
        self.ROI_FRONT = 0.50  # 전방 50cm 이내
        self.ROI_SIDE  = 0.20  # 좌우 20cm 이내 (절대값)
        
        # 2. 회전 보정 (뒤집힌 라이다 보정용 180도)
        self.LIDAR_ROTATION = np.pi 
        
        self.win_name = "LiDAR ROI Distance"
        self.img_size = 600
        self.scale = 500 
        
        cv2.namedWindow(self.win_name)

    def scan_callback(self, msg):
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        cx, cy = self.img_size // 2, self.img_size // 2 + 100
        
        ranges = np.array(msg.ranges)
        angles = np.arange(msg.angle_min, msg.angle_max, msg.angle_increment)
        
        min_len = min(len(ranges), len(angles))
        r = ranges[:min_len]
        theta = angles[:min_len]

        # 유효 데이터 필터링
        valid_idx = (r > 0.05) & (r < 2.0) & (np.isfinite(r))
        r = r[valid_idx]
        theta = theta[valid_idx]

        # 3. 회전 및 좌표 변환
        final_theta = theta + self.LIDAR_ROTATION
        x_points = r * np.cos(final_theta) # x: 전방 거리
        y_points = r * np.sin(final_theta) # y: 좌우 거리

        detected = False
        min_distance = 99.0 # 가장 가까운 거리를 찾기 위한 초기값 (충분히 큰 수)
        
        # 4. 점 하나하나 확인하며 그리기 & 최단 거리 찾기
        for x, y in zip(x_points, y_points):
            u = cx - int(y * self.scale) 
            v = cy - int(x * self.scale)
            
            # 박스 범위 체크 (절대값 사용)
            if 0 < x < self.ROI_FRONT and abs(y) < self.ROI_SIDE:
                detected = True
                
                # [핵심] 박스 안의 점들 중 '가장 가까운 점(최소 x)' 찾기
                if x < min_distance:
                    min_distance = x
                
                # 감지된 점은 빨간색
                if 0 <= u < self.img_size and 0 <= v < self.img_size:
                    cv2.circle(canvas, (u, v), 2, (0, 0, 255), -1)
            else:
                # 안전한 점은 초록색
                if 0 <= u < self.img_size and 0 <= v < self.img_size:
                    cv2.circle(canvas, (u, v), 1, (0, 255, 0), -1)

        # 5. 박스 및 텍스트 그리기
        box_x1 = cx - int(self.ROI_SIDE * self.scale)
        box_x2 = cx + int(self.ROI_SIDE * self.scale)
        box_y1 = cy - int(self.ROI_FRONT * self.scale)
        box_y2 = cy 
        
        box_color = (0, 0, 255) if detected else (255, 255, 0) # 감지 시 빨강
        cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), box_color, 2)
        
        # [결과 출력] 거리 표시
        if detected:
            # m -> cm 변환
            dist_cm = min_distance * 100 
            status_text = f"DIST: {dist_cm:.1f} cm"
            text_color = (0, 0, 255) # 빨강 텍스트
        else:
            status_text = "SAFE ZONE"
            text_color = (0, 255, 0) # 초록 텍스트
            
        cv2.putText(canvas, status_text, (cx - 100, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 2)
        
        # 로봇 위치
        cv2.circle(canvas, (cx, cy), 8, (255, 255, 255), -1)
        cv2.circle(canvas, (cx, cy-15), 4, (0, 0, 255), -1) 
        
        cv2.imshow(self.win_name, canvas)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = LidarRoiDistance()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()