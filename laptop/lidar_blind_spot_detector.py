import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import numpy as np

class LidarBlindSpotDetector(Node):
    def __init__(self):
        super().__init__('lidar_blind_spot_detector')
        
        # 1. 라이다 스캔 토픽 구독
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )
        
        # 2. 가려짐 판단 임계값 (0.2m = 20cm)
        # 라이다 바로 앞을 손으로 가리면 보통 0.15m 이하로 측정됩니다.
        self.threshold = 0.20 
        
        self.get_logger().info('라이다 가려짐 감지 노드가 시작되었습니다.')

    def scan_callback(self, msg):
        # 라이다 데이터(ranges)를 넘파이 배열로 변환 (연산 속도 향상)
        # RPLIDAR C1의 경우 0도는 정면, 시계 방향으로 데이터가 들어옵니다.
        ranges = np.array(msg.ranges)
        
        # 노이즈 제거: 0(측정불가)이나 inf(너무 먼 거리)를 큰 값으로 대체
        ranges[ranges < msg.range_min] = 99.0
        ranges[ranges > msg.range_max] = 99.0

        # 3. 360도 데이터를 4개 구역으로 나누기
        # 배열의 길이를 4등분합니다.
        num_points = len(ranges)
        q_size = num_points // 4
        
        # 구역 설정 (RPLIDAR 기준 인덱스 분할)
        # [주의] 제품마다 0도의 위치가 다를 수 있으니 테스트 후 조정이 필요할 수 있습니다.
        front_range = np.concatenate((ranges[-q_size//2:], ranges[:q_size//2])) # 315도 ~ 45도
        right_range = ranges[q_size//2 : q_size + q_size//2]                   # 45도 ~ 135도
        back_range  = ranges[q_size + q_size//2 : 2*q_size + q_size//2]        # 135도 ~ 225도
        left_range  = ranges[2*q_size + q_size//2 : 3*q_size + q_size//2]      # 225도 ~ 315도

        # 4. 각 구역별 가려짐 판단
        # 해당 구역의 최소 거리값이 임계값보다 작은지 확인
        status = []
        if np.min(front_range) < self.threshold: status.append("FRONT")
        if np.min(right_range) < self.threshold: status.append("RIGHT")
        if np.min(back_range)  < self.threshold: status.append("BACK")
        if np.min(left_range)  < self.threshold: status.append("LEFT")

        # 5. 결과 출력
        if status:
            print(f"⚠️ 가려짐 감지됨! 방향: {', '.join(status)}")
        else:
            print("✅ 모든 방향 깨끗함", end='\r')

def main(args=None):
    rclpy.init(args=args)
    node = LidarBlindSpotDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()