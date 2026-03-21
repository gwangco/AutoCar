#include <micro_ros_arduino.h>
#include <rcl/rcl.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <std_msgs/msg/int32_multi_array.h>
#include <RPi_Pico_TimerInterrupt.h>
#include <PicoEncoder.h>
#include <Servo.h>
#include "pico/multicore.h"

/* --- [CRITICAL] 링커 에러 해결 --- */
#include <ctype.h>
#ifdef __locale_ctype_ptr
  #undef __locale_ctype_ptr
#endif
extern "C" {
  const unsigned short* __locale_ctype_ptr(void) {
    static const unsigned short _ctype_table[257] = {0};
    return _ctype_table + 1;
  }
}

/* --- [핀 정의] 제공해주신 테스트 코드 기준 --- */
#define PIN_LED_MOT    0   // 모터 배터리 경고 (GP0)
#define PIN_LED_JET    1   // 젯슨 배터리 경고 (GP1)
#define PIN_MOTOR_DIR1 12  // 방향 제어 1
#define PIN_MOTOR_PWM  13  // PWM 속도 (10bit)
#define PIN_MOTOR_DIR2 14  // 방향 제어 2
#define PIN_SERVO      15  // 서보 모터
#define PIN_BAT_JET    29  // 젯슨 전압 측정 (ADC)
#define PIN_BAT_MOT    28  // 모터 전압 측정 (ADC)

// 제어 변수 (Core 간 공유)
volatile int target_v = 0, target_servo = 90;
volatile int cur_v = 0, cur_pwm = 0;
volatile long cur_pos = 0;
volatile int v_bat_j = 0, v_bat_m = 0;

// PD 파라미터 (적분 Ki 제거, 미분 Kd 유지)
float Ks = 70.0, Kv = 0.0425, Kp = 0.035, Kd = 0.1;
float prev_err = 0;

RPI_PICO_Timer ITimer0(0);
PicoEncoder encs[4];
Servo steering_servo;

// micro-ROS 객체
rcl_subscription_t sub_cmd;
rcl_publisher_t pub_status;
std_msgs__msg__Int32MultiArray msg_status;
std_msgs__msg__Int32MultiArray msg_sub;
rclc_executor_t executor;
rclc_support_t support;
rcl_allocator_t allocator;
rcl_node_t node;

// 모터 드라이버 구동 함수
void write_motor_pwm(int pwm) {
  pwm = constrain(pwm, -1023, 1023);
  if (pwm >= 0) {
    digitalWrite(PIN_MOTOR_DIR1, HIGH);
    digitalWrite(PIN_MOTOR_DIR2, LOW);
    analogWrite(PIN_MOTOR_PWM, pwm);
  } else {
    digitalWrite(PIN_MOTOR_DIR1, LOW);
    digitalWrite(PIN_MOTOR_DIR2, HIGH);
    analogWrite(PIN_MOTOR_PWM, abs(pwm));
  }
}

// 🔥 Core 1: PD 제어 및 엔코더 업데이트 (400Hz)
bool TimerHandler0(struct repeating_timer *t) {
  static int e_idx = 0;
  encs[e_idx].update();
  cur_v = (encs[e_idx].speed >> 4);
  cur_pos = (encs[e_idx].position >> 4);
  if (++e_idx > 3) e_idx = 0;

  // 1. 입력된 목표값(-1023 ~ 1023)을 실제 엔코더 속도 스케일(-23000 ~ 23000)로 매핑
  long mapped_target_v = map(target_v, -1023, 1023, -23000, 23000);

  float err = (float)mapped_target_v - cur_v;
  float ff = ((mapped_target_v > 0) ? 1 : (mapped_target_v < 0 ? -1 : 0)) * Ks + (mapped_target_v * Kv);
  
  // 2. 적분항(Ki * err_int) 제거, 비례(P)와 미분(D)만 사용하여 PWM 계산
  cur_pwm = (int)(ff + (Kp * err) + (Kd * (err - prev_err)));
  prev_err = err;

  write_motor_pwm(cur_pwm);
  return true;
}

// 구독 콜백: [목표속도, 서보각도] 수신
void cmd_cb(const void * msqin) {
  const std_msgs__msg__Int32MultiArray * msg = (const std_msgs__msg__Int32MultiArray *)msqin;
  if (msg->data.size >= 2) {
    // 수신되는 값은 -1023 ~ 1023 범위
    target_v = constrain(msg->data.data[0], -1023, 1023);
    target_servo = constrain(msg->data.data[1], 0, 180);
    steering_servo.write(target_servo);
  }
}

void setup() {
  set_microros_transports();
  
  pinMode(PIN_LED_MOT, OUTPUT); pinMode(PIN_LED_JET, OUTPUT);
  pinMode(PIN_MOTOR_DIR1, OUTPUT); pinMode(PIN_MOTOR_DIR2, OUTPUT);
  analogWriteFreq(20000);
  analogWriteResolution(10); // 0~1023 해상도

  for (int i=0; i<4; i++) { encs[i].begin(10); delay(10); }
  steering_servo.attach(PIN_SERVO);
  steering_servo.write(90); // 중앙 정렬

  delay(2000); // 에이전트 대기

  allocator = rcl_get_default_allocator();
  rclc_support_init(&support, 0, NULL, &allocator);
  // 🔥 노드 이름 변경
  rclc_node_init_default(&node, "pico_car_node1", "", &support);

  // 발행 메시지 메모리 할당: [속도, 위치, PWM, 젯슨ADC, 모터ADC]
  msg_status.data.capacity = 5;
  msg_status.data.size = 5;
  msg_status.data.data = (int32_t*)malloc(5 * sizeof(int32_t));

  // 구독 메시지 메모리 할당: [목표속도, 서보각도]
  msg_sub.data.capacity = 2;
  msg_sub.data.size = 2;
  msg_sub.data.data = (int32_t*)malloc(2 * sizeof(int32_t));

  // 🔥 토픽 이름 변경
  rclc_publisher_init_default(&pub_status, &node, ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32MultiArray), "vehicle_status1");
  rclc_subscription_init_default(&sub_cmd, &node, ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32MultiArray), "vehicle_cmd1");

  rclc_executor_init(&executor, &support.context, 1, &allocator);
  rclc_executor_add_subscription(&executor, &sub_cmd, &msg_sub, &cmd_cb, ON_NEW_DATA);

  // Core 1 기동
  multicore_launch_core1([](){ 
    ITimer0.attachInterruptInterval(2500, TimerHandler0);
    while(1) tight_loop_contents(); 
  });
}

void loop() {
  rclc_executor_spin_some(&executor, RCL_MS_TO_NS(10));
  
  static unsigned long last_time = 0;
  if (millis() - last_time > 50) {
    v_bat_j = analogRead(PIN_BAT_JET);
    v_bat_m = analogRead(PIN_BAT_MOT);

    // 배터리 LED 경고 로직
    digitalWrite(PIN_LED_MOT, (v_bat_m < 600) ? !digitalRead(PIN_LED_MOT) : HIGH);
    digitalWrite(PIN_LED_JET, (v_bat_j < 600) ? !digitalRead(PIN_LED_JET) : HIGH);

    // 데이터 패킹 (순서 엄격 준수)
    msg_status.data.data[0] = cur_v;
    msg_status.data.data[1] = (int32_t)cur_pos;
    msg_status.data.data[2] = cur_pwm;
    msg_status.data.data[3] = v_bat_j;
    msg_status.data.data[4] = v_bat_m;

    rcl_publish(&pub_status, &msg_status, NULL);
    last_time = millis();
  }
}