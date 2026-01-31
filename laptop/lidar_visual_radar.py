import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import cv2
import numpy as np

class LidarDistanceRadar(Node):
    def __init__(self):
        super().__init__('lidar_distance_radar')
        self.subscription = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        
        # 가려짐 판단 기준 (0.25m = 25cm)
        self.threshold = 0.25 
        self.win_name = "LiDAR Proximity Radar"
        self.img_size = 600    # 화면을 조금 더 키웠습니다.
        
        cv2.namedWindow(self.win_name)
        self.get_logger().info('거리 측정 레이더 노드가 시작되었습니다.')

    def scan_callback(self, msg):
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        center = (self.img_size // 2, self.img_size // 2)
        
        ranges = np.array(msg.ranges)
        # 유효하지 않은 데이터(inf, nan) 처리
        ranges[np.isnan(ranges) | np.isinf(ranges)] = 12.0 # C1 최대 측정 거리 근처로 설정
        
        num_points = len(ranges)
        q = num_points // 4
        
        # [수정된 방향 반영] 좌측(LEFT)과 우측(RIGHT) 인덱스 매핑
        sectors = {
            "FRONT": np.concatenate((ranges[-q//2:], ranges[:q//2])),
            "LEFT":  ranges[q//2 : q + q//2],           
            "BACK":  ranges[q + q//2 : 2*q + q//2],
            "RIGHT": ranges[2*q + q//2 : 3*q + q//2]    
        }
        
        sector_angles = {
            "FRONT": (-135, -45), "RIGHT": (-45, 45),
            "BACK":  (45, 135),   "LEFT":  (135, 225)
        }

        for name, data in sectors.items():
            # 1. 해당 구역의 최소 거리 계산
            min_dist = np.min(data)
            
            # 2. 색상 결정 (가까울수록 진한 빨간색)
            if min_dist < self.threshold:
                color = (0, 0, 255) # 위험 (빨강)
            elif min_dist < 1.0:
                color = (0, 165, 255) # 주의 (주황)
            else:
                color = (0, 255, 0) # 안전 (초록)
            
            # 3. 부채꼴 그리기
            start_angle, end_angle = sector_angles[name]
            cv2.ellipse(canvas, center, (220, 220), 0, start_angle, end_angle, color, -1)
            
            # 4. 거리 텍스트 표시 (cm 단위로 변환하여 출력)
            # 거리가 10m 이상이면 "Clear"라고 표시
            dist_text = f"{min_dist*100:.1f} cm" if min_dist < 10.0 else "Clear"
            
            text_pos = {
                "FRONT": (center[0]-50, center[1]-240),
                "BACK":  (center[0]-50, center[1]+260),
                "LEFT":  (center[0]-280, center[1]+10),
                "RIGHT": (center[0]+230, center[1]+10)
            }
            
            # 방향 이름 표시
            cv2.putText(canvas, name, text_pos[name], cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            # 실제 거리값 표시 (이름 바로 아래)
            dist_pos = (text_pos[name][0], text_pos[name][1] + 30)
            cv2.putText(canvas, dist_text, dist_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        # 중앙 로봇 표시
        cv2.circle(canvas, center, 40, (255, 255, 255), 2)
        cv2.putText(canvas, "ROBOT", (center[0]-30, center[1]+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(self.win_name, canvas)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = LidarDistanceRadar()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()