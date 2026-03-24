import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
import threading
import sys
import os
import tty
import termios

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# driver_dashboard_temp.py 와 동일 단위 설정
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SPEED_STEP    = 100   # W/S 1회 = ±100  (trackbar 1칸)
MAX_SPEED     = 5000  # Base Speed x100 최대 50 × 100
DEAD_ZONE     = 300   # Dead Zone x100 = 3 × 100
STEER_STEP    = 5     # A/D 1회 = ±5 degrees
STEER_CENTER  = 90    # 서보 중립
STEER_MIN     = 45    # 최대 좌회전
STEER_MAX     = 135   # 최대 우회전
SERVO_TRIM    = -20   # Servo Trim (100=center): 80 - 100 = -20


class WasdController(Node):
    def __init__(self):
        super().__init__('wasd_controller')
        self.pub = self.create_publisher(Int32MultiArray, 'vehicle_cmd', 10)
        self.create_subscription(Int32MultiArray, 'vehicle_status', self.status_cb, 10)

        self.target_v = 0
        self.target_s = STEER_CENTER
        self.actual_v = 0
        self.pwm      = 0
        self.pos      = 0
        self.bat_j    = 0
        self.bat_m    = 0
        self._lock    = threading.Lock()

    def status_cb(self, msg):
        if len(msg.data) >= 5:
            self.actual_v = msg.data[0]
            self.pos      = msg.data[1]
            self.pwm      = msg.data[2]
            self.bat_j    = msg.data[3]
            self.bat_m    = msg.data[4]
            self._draw()

    def _publish(self):
        """dashboard 의 publish_vehicle_cmd 와 동일 로직"""
        with self._lock:
            v = self.target_v
            s = self.target_s

        # Dead Zone 처리 (dashboard 동일)
        if 0 < v < DEAD_ZONE:
            v = 0

        # Servo Trim 적용 (dashboard 동일)
        final_s = max(0, min(180, s + SERVO_TRIM))

        msg = Int32MultiArray()
        msg.data = [int(v), int(final_s)]
        self.pub.publish(msg)

    def _draw(self):
        with self._lock:
            tv = self.target_v
            ts = self.target_s

        # 방향키 하이라이트
        W = "\033[92m[ W ]\033[0m" if tv > 0   else "\033[90m[ W ]\033[0m"
        S = "\033[91m[ S ]\033[0m" if tv == 0  else "\033[90m[ S ]\033[0m"
        A = "\033[94m[ A ]\033[0m" if ts < STEER_CENTER else "\033[90m[ A ]\033[0m"
        D = "\033[94m[ D ]\033[0m" if ts > STEER_CENTER else "\033[90m[ D ]\033[0m"

        # 속도 바 (20칸)
        spd_pct   = min(int(tv / MAX_SPEED * 20), 20)
        spd_bar   = "\033[92m" + "█" * spd_pct + "\033[90m" + "░" * (20 - spd_pct) + "\033[0m"

        # 조향 바 (21칸)
        steer_ratio = (ts - STEER_MIN) / max(STEER_MAX - STEER_MIN, 1)
        p = int(steer_ratio * 20)
        steer_bar = "\033[90m" + "-" * p + "\033[96m●\033[0m" + "\033[90m" + "-" * (20 - p) + "\033[0m"

        bat_ok    = self.bat_m >= 600
        bat_color = "\033[92m" if bat_ok else "\033[91m"
        bat_text  = "BAT OK " if bat_ok else "BAT LOW"

        sys.stdout.write("\033[16A")
        lines = [
            "┌──────────────────────────────────────────┐",
            "│         WASD Manual Controller           │",
            "├──────────────────────────────────────────┤",
           f"│    {W}  {A}  {D}  {S}               │",
            "│  [SPACE] E-STOP    [Q / ESC] QUIT        │",
            "├──────────────────────────────────────────┤",
           f"│  TARGET-V  \033[96m{tv:>5}\033[0m  {spd_bar}  │",
           f"│  ACTUAL-V  \033[92m{self.actual_v:>5}\033[0m  units                    │",
           f"│  PWM       \033[93m{self.pwm:>5}\033[0m  / 1023                  │",
           f"│  POS       {self.pos:>5}  counts                  │",
           f"│  STEERING  \033[94m{ts:>5}\033[0m°  L {steer_bar} R  │",
           f"│  BAT-JET   {self.bat_j:>5}  mV                     │",
           f"│  BAT-MOT   {bat_color}{self.bat_m:>5}\033[0m  mV  {bat_color}{bat_text}\033[0m              │",
            "│  ─────────────────────────────────────── │",
           f"│  W/S: ±{SPEED_STEP}/step  A/D: ±{STEER_STEP}°/step  MAX:{MAX_SPEED}      │",
            "└──────────────────────────────────────────┘",
        ]
        for line in lines:
            print(line)

    def keyboard_loop(self):
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while rclpy.ok():
                ch = sys.stdin.read(1)
                key = ch.lower()

                with self._lock:
                    if key == 'w':
                        self.target_v = min(self.target_v + SPEED_STEP, MAX_SPEED)
                    elif key == 's':
                        self.target_v = max(self.target_v - SPEED_STEP, 0)
                    elif key == 'a':
                        self.target_s = max(self.target_s - STEER_STEP, STEER_MIN)
                    elif key == 'd':
                        self.target_s = min(self.target_s + STEER_STEP, STEER_MAX)
                    elif key == ' ':           # E-STOP
                        self.target_v = 0
                        self.target_s = STEER_CENTER
                    elif key in ('q', '\x1b'): # Q 또는 ESC
                        self.target_v = 0
                        self.target_s = STEER_CENTER
                        self._publish()
                        break
                    else:
                        continue  # 다른 키는 무시 (publish 안 함)

                self._publish()
                self._draw()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    rclpy.init()
    node = WasdController()
    os.system('clear')
    print("=== WASD Manual Controller ===")
    print("-" * 44)
    print("\n" * 16)

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        node.keyboard_loop()
    except Exception as e:
        print(f"\n[ERROR] {e}")
    finally:
        # 종료 시 모터 정지 (dashboard 동일)
        stop_msg = Int32MultiArray()
        stop_msg.data = [0, STEER_CENTER]
        node.pub.publish(stop_msg)
        print("\n[INFO] 모터 정지 명령 발행 완료")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
