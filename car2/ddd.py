import serial
import struct

ser = serial.Serial('/dev/ttyACM0', 115200)
#ser = serial.Serial('COM3', 115200)


target_v = 5000   # 모터 속도 (-32768 ~ 32767)
target_ang = 90   # 서보 각도 (0 ~ 255)

packet = struct.pack('<BhB', 0xFE, target_v, target_ang)
ser.write(packet)