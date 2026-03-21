import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
import threading
import sys
import os

class CarDashboard(Node):
    def __init__(self):
        super().__init__('car_dashboard1') # 🔥 노드 이름 변경
        self.pub = self.create_publisher(Int32MultiArray, 'vehicle_cmd1', 10) # 🔥 토픽 이름 변경
        self.create_subscription(Int32MultiArray, 'vehicle_status1', self.status_cb, 10) # 🔥 토픽 이름 변경

        # 상태 변수
        self.target_v, self.actual_v, self.pwm, self.pos = 0, 0, 0, 0
        self.target_s = 90
        self.bat_j, self.bat_m = 0, 0

    def status_cb(self, msg):
        if len(msg.data) >= 5:
            # Pico에서 보낸 순서: [속도, 위치, PWM, 젯슨ADC, 모터ADC]
            self.actual_v = msg.data[0]
            self.pos      = msg.data[1]
            self.pwm      = msg.data[2]
            self.bat_j    = msg.data[3]
            self.bat_m    = msg.data[4]
            self.refresh_dashboard()

    def refresh_dashboard(self):
        # 화면 청소 및 출력 (8줄 위로)
        sys.stdout.write("\033[8A") 
        print(f"\033[96m [ TARGET-V ] {self.target_v:>7} / 1023\033[0m")
        print(f"\033[92m [ ACTUAL-V ] {self.actual_v:>7} units\033[0m")
        print(f"\033[93m [   PWM    ] {self.pwm:>7} / 1023\033[0m")
        print(f" [   POS    ] {self.pos:>7} counts")
        print(f"\033[94m [ STEERING ] {self.target_s:>7} degrees\033[0m")
        print(f"\033[95m [ BAT-JET  ] {self.bat_j:>7} ADC\033[0m")
        print(f"\033[95m [ BAT-MOT  ] {self.bat_m:>7} ADC\033[0m")
        print("-" * 40)

    def input_loop(self):
        while rclpy.ok():
            try:
                line = input("명령(속도 / s각도): ").strip().lower()
                sys.stdout.write("\033[1A\033[K")
                if not line: continue
                
                if line.startswith('s'):
                    self.target_s = int(line[1:])
                else:
                    # 입력된 속도 값을 -1023 ~ 1023 범위로 안전하게 제한
                    val = int(line)
                    self.target_v = max(-1023, min(1023, val))
                
                msg = Int32MultiArray()
                msg.data = [self.target_v, self.target_s]
                self.pub.publish(msg)
            except: pass

def main():
    rclpy.init()
    node = CarDashboard()
    os.system('clear')
    print("=== RC Car 1 Multi-Array Dashboard ===")
    print("-" * 40)
    print("\n" * 8)
    threading.Thread(target=node.input_loop, daemon=True).start()
    rclpy.spin(node)

if __name__ == '__main__':
    main()