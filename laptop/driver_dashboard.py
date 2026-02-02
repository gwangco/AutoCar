import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np
import time

class DriverDashboardHorizon(Node):
    def __init__(self):
        super().__init__('driver_dashboard_horizon')

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub_cam = self.create_subscription(
            CompressedImage, 'image_raw/compressed', self.cam_callback, qos_profile)
        self.sub_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, qos_profile)

        self.create_timer(0.03, self.process_frame)

        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(True)

        sw, sh = 960/640, 540/480
        self.K = np.array([[396.013*sw, 0.0, 286.071*sw], [0.0, 527.673*sh, 253.892*sh], [0.0, 0.0, 1.0]])
        self.D = np.array([-0.344681, 0.141938, 0.003868, -0.001154, 0.0])

        self.output_w = 1280
        self.output_h = 720
        self.dst_pts = np.float32([[0,0],[self.output_w,0],[self.output_w,self.output_h],[0,self.output_h]])

        self.latest_frame = None
        self.scan_ranges = np.array([])
        self.scan_angles = np.array([])
        self.prev_bev_params = None
        self.M = None

        self.warning_level = 0
        self.min_dist = 99.0
        self.fps = 0
        self.prev_time = time.time()

        self.win_dashboard = "Driver Dashboard (Main)"
        self.win_settings  = "Settings Panel"

        cv2.namedWindow(self.win_dashboard, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_dashboard, 1280, 720)
        cv2.namedWindow(self.win_settings, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_settings, 500, 700)

        self.init_trackbars()

    def init_trackbars(self):
        win = self.win_settings
        
        # 1. View Transform (시점 변환) - "View"로 통일
        cv2.createTrackbar("View Top W", win, 600, 800, lambda x: None)
        cv2.createTrackbar("View Btm W", win, 471, 800, lambda x: None)
        cv2.createTrackbar("View Top Y", win, 268, 540, lambda x: None)
        cv2.createTrackbar("View Btm Y", win, 539, 540, lambda x: None)
        
        # 2. Lidar Fusion (센서 융합) - "Lidar"와 "Zoom/Move" 사용
        cv2.createTrackbar("Lidar Zoom", win, 500, 1000, lambda x: None)   # Scale
        cv2.createTrackbar("Lidar Move X", win, 480, 1000, lambda x: None) # Pos X
        cv2.createTrackbar("Lidar Move Y", win, 500, 1000, lambda x: None) # Pos Y
        
        # 3. Warnings & Settings (경고 설정)
        cv2.createTrackbar("Cut Sky", win, 0, 400, lambda x: None)        # Horizon Cut
        cv2.createTrackbar("Warn Dist", win, 80, 200, lambda x: None)     # ROI Front
        cv2.createTrackbar("Warn Width", win, 30, 100, lambda x: None)    # ROI Side
        cv2.createTrackbar("Lidar Flip", win, 1, 1, lambda x: None)       # 180 Rotation
        
        # 4. Lane Detection (차선 인식) - H/S/V를 쉬운 단어로 표현
        # H(색상) -> Color
        cv2.createTrackbar("Lane Color Min", win, 15, 179, lambda x: None)
        cv2.createTrackbar("Lane Color Max", win, 45, 179, lambda x: None)
        # S(채도) -> Vivid (선명도)
        cv2.createTrackbar("Lane Vivid Min", win, 36, 255, lambda x: None)
        cv2.createTrackbar("Lane Vivid Max", win, 255, 255, lambda x: None)
        # V(명도) -> Light (밝기)
        cv2.createTrackbar("Lane Light Min", win, 145, 255, lambda x: None)
        cv2.createTrackbar("Lane Light Max", win, 255, 255, lambda x: None)

    def cam_callback(self, data):
        np_arr = np.frombuffer(data.data, np.uint8)
        self.latest_frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    def lidar_callback(self, msg):
        self.scan_ranges = np.array(msg.ranges)
        self.scan_angles = np.linspace(msg.angle_min, msg.angle_max, len(self.scan_ranges))

    def process_frame(self):
        if self.latest_frame is None:
            return

        raw = self.latest_frame.copy()
        h, w = raw.shape[:2]
        cx = w // 2
        win = self.win_settings

        # 변경된 영어 이름으로 값 가져오기
        w_top = cv2.getTrackbarPos("View Top W", win)
        w_btm = cv2.getTrackbarPos("View Btm W", win)
        y_top = cv2.getTrackbarPos("View Top Y", win)
        y_btm = cv2.getTrackbarPos("View Btm Y", win)

        bev_params = (w_top, w_btm, y_top, y_btm)
        src_pts = np.float32([[cx-w_top,y_top],[cx+w_top,y_top],[cx+w_btm,y_btm],[cx-w_btm,y_btm]])

        if bev_params != self.prev_bev_params:
            self.M = cv2.getPerspectiveTransform(src_pts, self.dst_pts)
            self.prev_bev_params = bev_params

        new_K,_ = cv2.getOptimalNewCameraMatrix(self.K,self.D,(w,h),0)
        undist = cv2.undistort(raw,self.K,self.D,None,new_K)
        bev = cv2.warpPerspective(undist,self.M,(self.output_w,self.output_h))
        final_view = bev

        horizon_y = cv2.getTrackbarPos("Cut Sky", win)
        if horizon_y > 0:
            cv2.rectangle(final_view,(0,0),(self.output_w,horizon_y),(0,0,0),-1)

        blurred = cv2.GaussianBlur(final_view,(5,5),0)
        hsv = cv2.cvtColor(blurred,cv2.COLOR_BGR2HSV)

        # 변경된 영어 이름 (Color, Vivid, Light)
        lower = np.array([cv2.getTrackbarPos("Lane Color Min", win),
                          cv2.getTrackbarPos("Lane Vivid Min", win),
                          cv2.getTrackbarPos("Lane Light Min", win)])
        upper = np.array([cv2.getTrackbarPos("Lane Color Max", win),
                          cv2.getTrackbarPos("Lane Vivid Max", win),
                          cv2.getTrackbarPos("Lane Light Max", win)])

        mask = cv2.inRange(hsv,lower,upper)
        kernel = np.ones((5,5),np.uint8)
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)

        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        lane_overlay = final_view.copy()

        left_count = right_count = 0
        for cnt in contours:
            if cv2.contourArea(cnt) > 400:
                x_box,y_box,w_box,h_box = cv2.boundingRect(cnt)
                cv2.rectangle(final_view,(x_box,y_box),(x_box+w_box,y_box+h_box),(255,255,0),2)

                Mmom = cv2.moments(cnt)
                if Mmom["m00"] != 0:
                    cx_lane = int(Mmom["m10"]/Mmom["m00"])
                    if cx_lane < self.output_w//2: left_count+=1
                    else: right_count+=1

                cv2.drawContours(lane_overlay,[cnt],-1,(0,255,127),-1)

        cv2.addWeighted(lane_overlay,0.3,final_view,0.7,0,final_view)

        # 융합 관련 이름 변경 (Lidar Zoom, Move)
        scale = cv2.getTrackbarPos("Lidar Zoom", win)
        offset_x = cv2.getTrackbarPos("Lidar Move X", win)-500
        offset_y = cv2.getTrackbarPos("Lidar Move Y", win)-500
        lidar_center_x = self.output_w//2 + offset_x
        lidar_bottom_y = self.output_h + offset_y

        # 경고 거리 이름 변경
        roi_front_m = cv2.getTrackbarPos("Warn Dist", win)/100.0
        roi_side_m  = cv2.getTrackbarPos("Warn Width", win)/100.0
        is_rot_180  = cv2.getTrackbarPos("Lidar Flip", win)==1

        roi_w_px = int(roi_side_m*scale)
        roi_h_px = int(roi_front_m*scale)

        self.warning_level = 0

        if len(self.scan_ranges) > 0:
            valid = (self.scan_ranges>0.05)&(self.scan_ranges<5.0)&np.isfinite(self.scan_ranges)
            r = self.scan_ranges[valid]
            theta = self.scan_angles[valid] + (np.pi if is_rot_180 else 0)

            x = r*np.cos(theta)
            y = r*np.sin(theta)

            u = (lidar_center_x - (y*scale)).astype(np.int32)
            v = (lidar_bottom_y - (x*scale)).astype(np.int32)

            screen = (u>=0)&(u<self.output_w)&(v>horizon_y)&(v<self.output_h)
            x_f,y_f,u_f,v_f = x[screen],y[screen],u[screen],v[screen]

            roi_mask = (x_f>0)&(x_f<roi_front_m)&(np.abs(y_f)<roi_side_m)
            danger_pts = np.sum(roi_mask)

            for uu,vv in zip(u_f[~roi_mask],v_f[~roi_mask]):
                cv2.circle(final_view,(uu,vv),2,(150,150,150),-1)

            if danger_pts > 5:
                self.min_dist = np.min(x_f[roi_mask])
                if self.min_dist < 0.5: self.warning_level=2
                elif self.min_dist < 0.8: self.warning_level=1

                for uu,vv in zip(u_f[roi_mask],v_f[roi_mask]):
                    cv2.circle(final_view,(uu,vv),5,(0,0,255),-1)

        box_color = (0,0,255) if self.warning_level==2 else (0,165,255) if self.warning_level==1 else (200,200,200)
        thickness = 3 if self.warning_level else 1
        cv2.rectangle(final_view,(lidar_center_x-roi_w_px,lidar_bottom_y-roi_h_px),
                                   (lidar_center_x+roi_w_px,lidar_bottom_y),
                                   box_color,thickness)

        header_h = 60
        cv2.rectangle(final_view,(0,0),(self.output_w,header_h),(20,20,20),-1)

        dt = time.time()-self.prev_time
        self.prev_time=time.time()
        fps_now = 1/dt if dt>0 else 0
        self.fps = 0.9*self.fps + 0.1*fps_now

        cv2.putText(final_view,f"FPS: {self.fps:.1f}",(20,40),cv2.FONT_HERSHEY_DUPLEX,0.8,(200,200,200),1)
        cv2.putText(final_view,f"L:{left_count} R:{right_count}",(200,40),cv2.FONT_HERSHEY_DUPLEX,0.8,(0,255,0),1)

        if self.warning_level==2:
            cv2.putText(final_view,f"STOP {self.min_dist*100:.0f}cm",(self.output_w//2-120,40),
                        cv2.FONT_HERSHEY_DUPLEX,1,(0,0,255),2)
        elif self.warning_level==1:
            cv2.putText(final_view,f"SLOW {self.min_dist*100:.0f}cm",(self.output_w//2-120,40),
                        cv2.FONT_HERSHEY_DUPLEX,1,(0,165,255),2)
        else:
            cv2.putText(final_view,"STATUS: SAFE",(self.output_w//2-120,40),
                        cv2.FONT_HERSHEY_DUPLEX,0.9,(255,255,255),1)

        cv2.imshow(self.win_dashboard, final_view)
        if cv2.waitKey(1)&0xFF==ord('q'):
            rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = DriverDashboardHorizon()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__=='__main__':
    main()