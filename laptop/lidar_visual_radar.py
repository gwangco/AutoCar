import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import cv2
import numpy as np

class LidarVisualRadar(Node):
    def __init__(self):
        super().__init__('lidar_visual_radar')
        self.subscription = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        
        # 설정값
        self.threshold = 0.25  # 가려짐 판단 기준 (25cm)
        self.win_name = "LiDAR Blind Spot Radar"
        self.img_size = 500    # 창 크기 (500x500)
        
        cv2.namedWindow(self.win_name)
        self.get_logger().info('시각화 레이더 노드가 시작되었습니다.')

    def scan_callback(self, msg):
        # 1. 배경 이미지 생성 (검은색)
        canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        center = (self.img_size // 2, self.img_size // 2)
        
        # 2. 라이다 데이터 처리
        ranges = np.array(msg.ranges)
        ranges[np.isnan(ranges) | np.isinf(ranges)] = 99.0 # 예외 처리
        
        num_points = len(ranges)
        q = num_points // 4
        
        # 구역 분할
        sectors = {
            "FRONT": np.concatenate((ranges[-q//2:], ranges[:q//2])),
            "RIGHT": ranges[q//2 : q + q//2],
            "BACK":  ranges[q + q//2 : 2*q + q//2],
            "LEFT":  ranges[2*q + q//2 : 3*q + q//2]
        }
        
        # 3. 레이더 그리기 및 가려짐 표시
        # 각 방향별 부채꼴 각도 정의 (OpenCV 기준: 0도가 오른쪽, 시계방향)
        sector_angles = {
            "FRONT": (-135, -45), # 위
            "RIGHT": (-45, 45),   # 오른쪽
            "BACK":  (45, 135),   # 아래
            "LEFT":  (135, 225)   # 왼쪽
        }

        for name, data in sectors.items():
            is_blocked = np.min(data) < self.threshold #
            color = (0, 0, 255) if is_blocked else (0, 255, 0) # 가려지면 빨강, 깨끗하면 초록
            
            # 부채꼴 그리기
            start_angle, end_angle = sector_angles[name]
            cv2.ellipse(canvas, center, (200, 200), 0, start_angle, end_angle, color, -1)
            
            # 텍스트 표시
            text_pos = {
                "FRONT": (center[0]-30, center[1]-210),
                "BACK":  (center[0]-30, center[1]+230),
                "LEFT":  (center[0]-240, center[1]+10),
                "RIGHT": (center[0]+210, center[1]+10)
            }
            cv2.putText(canvas, name, text_pos[name], cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 4. 중앙 로봇 아이콘 (원)
        cv2.circle(canvas, center, 30, (255, 255, 255), 2)
        cv2.putText(canvas, "ROBOT", (center[0]-25, center[1]+5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # 5. 화면 출력
        cv2.imshow(self.win_name, canvas)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = LidarVisualRadar()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()