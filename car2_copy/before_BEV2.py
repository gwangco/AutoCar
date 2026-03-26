import cv2
import numpy as np
import os

def generate_fov_map(w, h, cx, cy, omega, zoom):
    sc = max(w, h) / 2.0
    U, V = np.meshgrid(np.arange(w), np.arange(h))
    X = (U - (w / 2.0)) / (sc * zoom)
    Y = (V - (h / 2.0)) / (sc * zoom)
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)
    
    if omega < 1e-5:
        return U.astype(np.float32), V.astype(np.float32)
        
    Rd = (1.0 / omega) * np.arctan(2.0 * R * np.tan(omega / 2.0))
    map_x = (Rd * np.cos(Theta) * sc + cx).astype(np.float32)
    map_y = (Rd * np.sin(Theta) * sc + cy).astype(np.float32)
    
    return map_x, map_y

def main():
    # 🔥 [핵심 트릭] SSH X11 포워딩 충돌 방지
    # 카메라가 초기화되는 동안만 임시로 DISPLAY 환경변수를 숨깁니다.
    original_display = os.environ.get('DISPLAY')
    if original_display:
        del os.environ['DISPLAY']

    # GStreamer 파이프라인 (sensor-id=0 명시)
    pipeline = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
        "nvvidconv flip-method=2 ! video/x-raw, width=640, height=480, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink drop=True"
    )
    
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    
    # 카메라가 성공적으로 열린 후, cv2.imshow(창 띄우기)를 위해 DISPLAY 변수 복구
    if original_display:
        os.environ['DISPLAY'] = original_display

    if not cap.isOpened():
        print("Error : GStreamer 파이프라인으로 카메라를 열 수 없습니다.")
        return

    win_name = "Camera Calibration Tool"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    def nothing(x): pass

    cv2.createTrackbar("Center X", win_name, 320, 640, nothing)
    cv2.createTrackbar("Center Y", win_name, 240, 480, nothing)
    cv2.createTrackbar("Zoom", win_name, 1000, 3000, nothing) 
    cv2.createTrackbar("Omega", win_name, 870, 2000, nothing) 

    prev_params = None
    map_x, map_y = None, None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("프레임을 읽을 수 없습니다.")
            break

        h, w = frame.shape[:2]
 
        val_cx = cv2.getTrackbarPos("Center X", win_name)
        val_cy = cv2.getTrackbarPos("Center Y", win_name)
        val_zoom = cv2.getTrackbarPos("Zoom", win_name)
        val_omega = cv2.getTrackbarPos("Omega", win_name)
     
        cx = float(val_cx)
        cy = float(val_cy)
        zoom = max(1, val_zoom) / 1000.0  
        omega = val_omega / 1000.0 + 1e-5  

        current_params = (w, h, cx, cy, omega, zoom)

        if current_params != prev_params:
            map_x, map_y = generate_fov_map(w, h, cx, cy, omega, zoom)
            prev_params = current_params

        undistorted = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        overlay = undistorted.copy()
        cv2.rectangle(overlay, (10, 10), (320, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, undistorted, 0.4, 0, undistorted)

        cv2.putText(undistorted, f"[ CURRENT SETTINGS ]", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(undistorted, f"Center X : {int(cx)}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(undistorted, f"Center Y : {int(cy)}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(undistorted, f"Zoom     : {zoom:.3f}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(undistorted, f"Omega    : {omega:.3f}", (170, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        cv2.imshow(win_name, undistorted)

        if cv2.waitKey(1) & 0xFF == 27:   
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()