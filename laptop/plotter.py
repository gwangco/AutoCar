import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import threading

class MotorVisualizer(Node):
    def __init__(self):
        super().__init__('motor_visualizer')
        
        # 데이터 저장 버퍼 (최근 100개 데이터)
        self.max_pts = 100
        self.target_v = deque([0]*self.max_pts, maxlen=self.max_pts)
        self.actual_v = deque([0]*self.max_pts, maxlen=self.max_pts)
        self.pos_data = deque([0]*self.max_pts, maxlen=self.max_pts)

        # 구독자 설정
        self.create_subscription(Int32, 'motor_cmd', self.target_cb, 10)
        self.create_subscription(Int32, 'motor_speed', self.actual_cb, 10)
        self.create_subscription(Int32, 'motor_position', self.pos_cb, 10)

        # 그래프 초기 설정
        plt.style.use('dark_background')
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # 속도 그래프 (상단)
        self.line_t, = self.ax1.plot(range(self.max_pts), self.target_v, label='Target V', color='#ff4757', lw=2)
        self.line_a, = self.ax1.plot(range(self.max_pts), self.actual_v, label='Actual V', color='#1e90ff', lw=2)
        self.ax1.set_title("Velocity Real-time Monitor")
        self.ax1.legend(loc='upper right')
        self.ax1.grid(alpha=0.2)

        # 위치 그래프 (하단)
        self.line_p, = self.ax2.plot(range(self.max_pts), self.pos_data, label='Encoder Pos', color='#2ed573', lw=2)
        self.ax2.set_title("Encoder Position")
        self.ax2.legend(loc='upper right')
        self.ax2.grid(alpha=0.2)
        
        plt.tight_layout()

    def target_cb(self, msg): self.target_v.append(msg.data)
    def actual_cb(self, msg): self.actual_v.append(msg.data)
    def pos_cb(self, msg): self.pos_data.append(msg.data)

    def update_plot(self, frame):
        # 데이터 업데이트
        self.line_t.set_ydata(self.target_v)
        self.line_a.set_ydata(self.actual_v)
        self.line_p.set_ydata(self.pos_data)

        # Y축 자동 범위 조절
        for ax in [self.ax1, self.ax2]:
            ax.relim()
            ax.autoscale_view()
        return self.line_t, self.line_a, self.line_p

def main():
    rclpy.init()
    node = MotorVisualizer()

    # ROS2 스핀을 별도 스레드에서 실행
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()

    # 애니메이션 실행
    ani = FuncAnimation(node.fig, node.update_plot, interval=50, blit=False)
    plt.show()

    rclpy.shutdown()

if __name__ == '__main__':
    main()