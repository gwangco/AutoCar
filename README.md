# 🏎️ Autonomous Lane Driving Project

> **자율 주행 대회 프로젝트**
> 
> Jetson Orin Nano와 ROS 2를 활용하여 실시간 차선 인식 및 자율 주행을 구현했습니다.

<br>

## 🛠 Tech Stack
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![C++](https://img.shields.io/badge/c++-%2300599C.svg?style=for-the-badge&logo=c%2B%2B&logoColor=white)
![ROS2](https://img.shields.io/badge/ros2-%2322314E.svg?style=for-the-badge&logo=ros&logoColor=white)
![Arduino](https://img.shields.io/badge/-Arduino-00979D?style=for-the-badge&logo=Arduino&logoColor=white)

<br>

## 📂 Repository Structure
```text
├── arduino/           # 모터 제어 및 센서 데이터 처리 (Micro-ROS)
├── jetson/            # 메인 프로세싱 (차선 인식, 경로 계획)
├── laptop/            # 모니터링 및 Rviz2 시각화 환경
├── wasdcontroller/    # 수동 제어를 위한 컨트롤러 스크립트
├── car1/              # 1호기 설정 파일 및 노드
└── car2/              # 2호기 최적화 및 주행 코드
