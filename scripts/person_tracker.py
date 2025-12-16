#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, CompressedImage
from cv_bridge import CvBridge 
from rclpy.logging import LoggingSeverity
from geometry_msgs.msg import PoseStamped
from person_following_robot.msg import TrackedObject
import pyrealsense2 as rs


import os
import os.path as osp
import cv2
import numpy as np
import torch
from yolox.data.data_augment import preproc
from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess,get_path
from yolox.utils.visualize import plot_tracking
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer



class ByteParams():
    '''
    The parametes needed for the ByteTracker and  YoloX detector
    This replaces the original argparse 
    '''

    def __init__(self,exp_file="",
                model_file="",
                device="gpu",
                fp16=False,
                fuse=False) -> None:
        ##Detector(YoloX) parameters
        self.name=None
        self.exp_file=exp_file
        self.ckpt=model_file
        self.camid=0
        self.device=device
        self.conf=None #Float test confidence
        self.nms=None # Float test nms threshold
        self.tsize=416 # int test image size (Optimized for Speed)
        self.fps=30 # int frame rate
        self.fp16=fp16 # Bool action="store_true", help="Adopting mix precision evaluating
        self.fuse=fuse # Bool  action="store_true",help="Fuse conv and bn for testing
        self.trt=False # Bool  action="store_true", help="Using TensorRT model for testing
        ##Tracking parameters
        self.track_thresh=0.5 # help="tracking confidence threshold
        self.track_buffer = 30 # the frames for keep lost tracks
        self.match_thresh = 0.8 # matching threshold for tracking
        self.aspect_ratio_thresh=1.6 # threshold for filtering out boxes of which aspect ratio are above the given value
        self.min_box_area=10 # filter out tiny boxes
        self.mot20=False # test mot20.

class Predictor(object):
    def __init__(
        self,
        model,
        exp,
        trt_file=None,
        decoder=None,
        device=torch.device("cpu"),
        fp16=False
    ):

        self.model = model
        self.decoder = decoder
        self.num_classes = exp.num_classes
        self.confthre = exp.test_conf
        self.nmsthre = exp.nmsthre
        self.test_size = exp.test_size
        self.device = device
        self.fp16 = fp16
        # if trt_file is not None:
        #     from torch2trt import TRTModule

        #     model_trt = TRTModule()
        #     model_trt.load_state_dict(torch.load(trt_file))

        #     x = torch.ones((1, 3, exp.test_size[0], exp.test_size[1]), device=device)
        #     self.model(x)
        #     self.model = model_trt
        self.rgb_means = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

    def inference(self, img, timer):
        img_info = {"id": 0}
        if isinstance(img, str):
            img_info["file_name"] = osp.basename(img)
            img = cv2.imread(img)
        else:
            img_info["file_name"] = None

        height, width = img.shape[:2]
        img_info["height"] = height
        img_info["width"] = width
        img_info["raw_img"] = img

        img, ratio = preproc(img, self.test_size, self.rgb_means, self.std)
        img_info["ratio"] = ratio
        img = torch.from_numpy(img).unsqueeze(0).float().to(self.device)
        if self.fp16:
            img = img.half()  # to FP16

        with torch.no_grad():
            timer.tic()
            outputs = self.model(img)
            if self.decoder is not None:
                outputs = self.decoder(outputs, dtype=outputs.type())
            outputs = postprocess(
                outputs, self.num_classes, self.confthre, self.nmsthre
            )
        return outputs, img_info




class TrackerByte(Node):
    def __init__(self,predictor,exp,args):
        super().__init__('byte_tracker')
        self._subscriber_camera_image_raw = self.create_subscription(
                                                Image,
                                                '/camera/color/image_raw',
                                                self.camera_image_raw_callback,
                                                10)
        self._subscriber_camera_image_raw 
        
        self._subscriber_camera_image_depth = self.create_subscription(
                                                    Image,
                                                    '/camera/aligned_depth_to_color/image_raw',
                                                    self.camera_image_depth_callback,
                                                    10)
        self._subscriber_camera_image_depth  


        self.publisher_tracked_person = self.create_publisher(
                                        PoseStamped,
                                        'tracked_person/position', 
                                        10)
        
        # Publisher for visualization image (Compressed)
        self.publisher_viz_image = self.create_publisher(
                                        CompressedImage,
                                        'tracked_person/visualization/compressed',
                                        10)
        
        # FPS calculation
        self.fps_start_time = self.get_clock().now()
        self.fps_frame_count = 0
        self.current_fps = 0.0

        # Camera info subscription for dynamic intrinsics (Backup)
        self._subscriber_camera_info = self.create_subscription(
                                        CameraInfo,
                                        '/camera/camera/color/camera_info',
                                        self.camera_info_callback,
                                        10)
        
        # Initialize with Hardcoded Intrinsics from verification
        self.depth_intrinsic = rs.intrinsics()
        self.depth_intrinsic.width = 424
        self.depth_intrinsic.height = 240
        self.depth_intrinsic.ppx = 214.51475524902344
        self.depth_intrinsic.ppy = 126.34537506103516
        self.depth_intrinsic.fx = 302.023193359375
        self.depth_intrinsic.fy = 301.7899475097656
        self.depth_intrinsic.model = rs.distortion.brown_conrady
        self.depth_intrinsic.coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]

        #Tracking leader - track first person detected
        self.tracked_idx=-1
        self.target_hist = None  # To store the color histogram of the target
        self.tracked_person_pose = PoseStamped()

        self.cvbridge = CvBridge()
        self.robot_stream_colour = None
        self.robot_stream_depth = None  # Initialize depth stream
        self.predictor=predictor
        self.args=args
        self.exp=exp
        self.tracker = BYTETracker(self.args, frame_rate=30)
        self.timer = Timer()
        self.frame_id = 0
        self.results = []

    def camera_info_callback(self, msg):
        """Callback to update camera intrinsics from CameraInfo topic"""
        if self.depth_intrinsic is None:
            self.depth_intrinsic = rs.intrinsics()
            self.depth_intrinsic.width = msg.width
            self.depth_intrinsic.height = msg.height
            self.depth_intrinsic.ppx = msg.k[2]
            self.depth_intrinsic.ppy = msg.k[5]
            self.depth_intrinsic.fx = msg.k[0]
            self.depth_intrinsic.fy = msg.k[4]
            self.depth_intrinsic.model = rs.distortion.brown_conrady
            self.depth_intrinsic.coeffs = list(msg.d)
            self.get_logger().info(f"Updated camera intrinsics: {msg.width}x{msg.height}")
            # Unsubscribe after getting intrinsics
            self.destroy_subscription(self._subscriber_camera_info)

    def camera_image_raw_callback(self,msg):
        '''
        Raw image of camera
        '''
        self.robot_stream_colour=cv2.cvtColor(self.cvbridge.imgmsg_to_cv2(msg) ,cv2.COLOR_BGR2RGB)
        self.imageflow_demo()

    def compute_histogram(self, bbox):
        """Compute HSV histogram for a bounding box"""
        # Ensure bbox is within image bounds
        h, w, _ = self.robot_stream_colour.shape
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(0, min(x2, w-1))
        y2 = max(0, min(y2, h-1))
        
        if x2 <= x1 or y2 <= y1:
            return None
            
        roi = self.robot_stream_colour[y1:y2, x1:x2]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        
        # Calculate histogram (use H and S channels only for color robustness)
        hist = cv2.calcHist([hsv_roi], [0, 1], None, [180, 256], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist


    def camera_image_depth_callback(self,msg):

        '''
        Call back function for camera depth and decode
        using passthrough
        The size of the image is (480, 640)

        '''
        robot_stream_depth = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding="passthrough") 
        ## The scale of depth pixels is 0.001|  16bit depth, one unit is 1 mm | taken from data sheet 
        self.robot_stream_depth = np.array(robot_stream_depth, dtype=np.uint16)*0.001

    def check_leader(self,tracked_bboxs,ids):
        '''
        Track the first person detected. Once a person is being tracked,
        continue tracking that same person ID.

        Parameters
        ----------
        tracked_bboxs : (x1,y1,w,h) 

        Returns
        --------
        Bbox corners values   
        '''
        bbox=[]  
        lead_idx=None
        
        # Check if the tracked leader id is still available 
        for index,id in enumerate(ids):
            if id==self.tracked_idx:
                lead_idx=index
                break
        
        # IMPORTANT: HISTOGRAM RE-IDENTIFICATION
        
        # 1. Update histogram if we are tracking someone
        if lead_idx is not None:
            # We found our tracked ID. Update its histogram (adaptive)
            x1=int(tracked_bboxs[lead_idx][0])
            y1=int(tracked_bboxs[lead_idx][1])
            w=int(tracked_bboxs[lead_idx][2])
            h=int(tracked_bboxs[lead_idx][3]) 
            curr_hist = self.compute_histogram([x1, y1, x1+w, y1+h])
            if curr_hist is not None:
                if self.target_hist is None:
                    self.target_hist = curr_hist
                else:
                    # Rolling update (keep 90% old, 10% new to adapt slowly)
                    self.target_hist = cv2.addWeighted(self.target_hist, 0.9, curr_hist, 0.1, 0)
        
        # 2. If lost, search for matching histogram in current candidates
        if lead_idx is None and self.tracked_idx != -1 and self.target_hist is not None:
            best_match_score = 0.0
            best_match_idx = -1
            
            for index, id in enumerate(ids):
                # Compute hist for this candidate
                x1=int(tracked_bboxs[index][0])
                y1=int(tracked_bboxs[index][1])
                w=int(tracked_bboxs[index][2])
                h=int(tracked_bboxs[index][3])
                cand_hist = self.compute_histogram([x1, y1, x1+w, y1+h])
                
                if cand_hist is not None:
                    # Compare: Correlation method (0 to 1, 1 is perfect)
                    score = cv2.compareHist(self.target_hist, cand_hist, cv2.HISTCMP_CORREL)
                    if score > best_match_score:
                        best_match_score = score
                        best_match_idx = index
                        
            # Threshold for re-identification (e.g. 0.5 correlation)
            if best_match_score > 0.5:
                lead_idx = best_match_idx
                self.tracked_idx = ids[lead_idx]  # UPDATE ID to the new one
                self.get_logger().info(f"RE-ACQUIRED TARGET! Match Score: {best_match_score:.2f}. New ID: {self.tracked_idx}")
            else:
                pass # Still lost

        # 3. Initial Lock (if no one tracked)
        if self.tracked_idx == -1:
            # Only pick a new target if we aren't tracking anyone
            if len(ids) > 0:
                lead_idx = 0
                self.tracked_idx = ids[0]
                self.get_logger().info(f"CAPTURED TARGET: Locked onto person with ID {self.tracked_idx}")
        
        # Get the bounding box coordinates of the leader
        if lead_idx is not None:                    
            x1=int(tracked_bboxs[lead_idx][0])
            y1=int(tracked_bboxs[lead_idx][1])
            w=int(tracked_bboxs[lead_idx][2])
            h=int(tracked_bboxs[lead_idx][3]) 
            bbox=[[x1,y1],[x1+w,y1+h]]
            self.last_seen_time = self.get_clock().now()
        else:
            # Target lost, but we keep self.tracked_idx to prevent switching
            pass
            
        return bbox

    def get_position(self,tracked_bbox):
        '''
        Get the distance to the person 
        Removes outliers and get the average distance to 
        the mid point of the bounding box

        Params:
        --------
        tracked box : Top left corner of bounding box,Bottom right corner of bounding box

        Returns:
        -------
        position [x,y,z] the 3D coordinates of pixels p1,p2 the 3D points in camera frame 
        
        '''
        # Check if depth data is available
        if self.robot_stream_depth is None or self.depth_intrinsic is None:
            return None
            
        #Clipping bbox cooridinates outside the frame
        # Coordinate Scaling due to resolution mismatch (RGB: 424x240, Depth: 480x270)
        # We need to map the RGB bbox coordinates to the Depth image coordinates
        depth_h, depth_w = self.robot_stream_depth.shape[:2]
        rgb_h, rgb_w = self.robot_stream_colour.shape[:2]
        
        # Calculate center of RGB bbox first
        x = int((tracked_bbox[0][0] + tracked_bbox[1][0]) / 2)
        y = int((tracked_bbox[0][1] + tracked_bbox[1][1]) / 2)
        x1 = tracked_bbox[0][0]
        x2 = tracked_bbox[1][0]
        y1 = tracked_bbox[1][1]
        y2 = tracked_bbox[1][1]
        
        scale_x = depth_w / rgb_w
        scale_y = depth_h / rgb_h
        
        # Scale the center point
        depth_x = int(x * scale_x)
        depth_y = int(y * scale_y)
        
        # Scale the ROI dimensions
        roi_w = max(1, int(((x2-x1) * 0.2) * scale_x))
        roi_h = max(1, int(((y2-y1) * 0.2) * scale_y))
        
        roi_x1 = max(0, depth_x - roi_w // 2)
        roi_x2 = min(depth_w, depth_x + roi_w // 2)
        roi_y1 = max(0, depth_y - roi_h // 2)
        roi_y2 = min(depth_h, depth_y + roi_h // 2)
        
        if roi_x2 > roi_x1 and roi_y2 > roi_y1:
            depth_roi = self.robot_stream_depth[roi_y1:roi_y2, roi_x1:roi_x2]
            # Filter out zeros (invalid depth)
            valid_depths = depth_roi[depth_roi > 0]
            
            if len(valid_depths) > 0:
                depth = np.median(valid_depths)
                depth = 0.0
        else:
            # Fallback to center pixel (scaled)
            depth_x = min(depth_w - 1, max(0, depth_x))
            depth_y = min(depth_h - 1, max(0, depth_y))
            depth = self.robot_stream_depth[depth_y, depth_x]

        pixel_point=[float(x),float(y)]
        position=rs.rs2_deproject_pixel_to_point(self.depth_intrinsic ,pixel_point,depth)
        
        self.get_logger().info(f"Pixel: {pixel_point}, Depth: {depth:.3f}, 3D: {position}, Intrinsics: {self.depth_intrinsic.width}x{self.depth_intrinsic.height}, fx={self.depth_intrinsic.fx}, ppx={self.depth_intrinsic.ppx}")
        
        return position

    def imageflow_demo(self):  
        frame = self.robot_stream_colour
        if (self.robot_stream_colour) is not None:
            outputs, img_info = self.predictor.inference(frame, self.timer)
            if outputs[0] is not None:
                online_targets = self.tracker.update(outputs[0], [img_info['height'], img_info['width']], self.exp.test_size)
                online_tlwhs = []
                online_ids = []
                online_scores = []
                for t in online_targets:
                    tlwh = t.tlwh
                    tid = t.track_id
                    vertical = tlwh[2] / tlwh[3] > self.args.aspect_ratio_thresh
                    if tlwh[2] * tlwh[3] > self.args.min_box_area and not vertical:
                        online_tlwhs.append(tlwh)
                        online_ids.append(tid)
                        online_scores.append(t.score)
                        self.results.append(
                            f"{self.frame_id},{tid},{tlwh[0]:.2f},{tlwh[1]:.2f},{tlwh[2]:.2f},{tlwh[3]:.2f},{t.score:.2f},-1,-1,-1\n"
                        )
                self.timer.toc()
                self.get_logger().info(f"the image dimensions are {img_info['height']}, {img_info['width']}")
                

                tracked_bbox=self.check_leader(online_tlwhs, online_ids)
                #Leader is available publish leader pose 
                if len(tracked_bbox)>0:
                    cv2.rectangle(self.robot_stream_colour,tracked_bbox[0],tracked_bbox[1], (255,0,0), 2, 1)
                    tracked_position=self.get_position(tracked_bbox)
                    
                    # Only publish and display if we have depth data
                    if tracked_position is not None:
                        print_pos=str(round(tracked_position[2],2))+" m"
                        cv2.putText(self.robot_stream_colour, print_pos, (tracked_bbox[0][0]+10,tracked_bbox[0][1]),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75,(0,255,0),2)
                        center=(int((tracked_bbox[0][0]+tracked_bbox[1][0])/2),int((tracked_bbox[0][1]+tracked_bbox[1][1])/2))
                        cv2.circle(self.robot_stream_colour, center, 4, (0,255,0), 2)

                        self.tracked_person_pose.header.stamp = self.get_clock().now().to_msg()
                        self.tracked_person_pose.header.frame_id = "base_link"

                        self.tracked_person_pose.pose.position.x = tracked_position[0]
                        self.tracked_person_pose.pose.position.y = tracked_position[1]
                        self.tracked_person_pose.pose.position.z = tracked_position[2]

                        self.tracked_person_pose.pose.orientation.x = 0.0
                        self.tracked_person_pose.pose.orientation.y = 0.0
                        self.tracked_person_pose.pose.orientation.z = 0.0
                        self.tracked_person_pose.pose.orientation.w = 1.0
                        self.publisher_tracked_person.publish(self.tracked_person_pose)
                    else:
                        # Show that we're tracking but waiting for depth
                        cv2.putText(self.robot_stream_colour, "Waiting for depth data", (tracked_bbox[0][0]+10,tracked_bbox[0][1]),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75,(255,255,0),2)


                else:
                    cv2.putText(self.robot_stream_colour, "No person being tracked", (100,80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75,(0,0,255),2)



            else:
                self.timer.toc()
            
            
            # Calculate FPS
            self.fps_frame_count += 1
            now = self.get_clock().now()
            dt = (now - self.fps_start_time).nanoseconds / 1e9
            if dt > 1.0:
                self.current_fps = self.fps_frame_count / dt
                self.fps_frame_count = 0
                self.fps_start_time = now
                self.get_logger().info(f"Tracker FPS: {self.current_fps:.2f}")

            # Draw FPS on image
            cv2.putText(self.robot_stream_colour, f"FPS: {self.current_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Publish visualization image as CompressedImage (JPEG)
            # Resize first
            h, w = self.robot_stream_colour.shape[:2]
            scale = 640.0 / w
            new_h = int(h * scale)
            viz_img_small = cv2.resize(self.robot_stream_colour, (640, new_h))
            
            # Compress to JPEG
            viz_msg = CompressedImage()
            viz_msg.header.stamp = self.get_clock().now().to_msg()
            viz_msg.header.frame_id = "camera_color_optical_frame"
            viz_msg.format = "jpeg"
            viz_msg.data = np.array(cv2.imencode('.jpg', viz_img_small)[1]).tobytes()
            
            self.publisher_viz_image.publish(viz_msg)
            
            # Optional: Keep OpenCV window for local display (comment out if not needed)
            # cv2.imshow("Tracked",self.robot_stream_colour)
            # cv2.waitKey(1)
        else:
            pass
        self.frame_id += 1





def main(args=None):
    
    #Start of ROS node

    rclpy.logging._root_logger.log(
        'Starting person tracking  ...',
        LoggingSeverity.INFO
    )
    rclpy.init(args=args)


    library_path=get_path()
    experiment_file=osp.join(library_path,'exps/example/mot/yolox_tiny_mix_det.py')
    model_file=osp.join(library_path,'pretrained/bytetrack_tiny_mot17.pth.tar')
    
    # Auto-detect GPU availability and use it if possible
    use_cuda = torch.cuda.is_available()
    device = "gpu" if use_cuda else "cpu"
    fp16 = use_cuda  # Enable FP16 only on GPU
    fuse = True
    
    rclpy.logging._root_logger.log(
        f"Using device: {device.upper()} (CUDA available: {use_cuda})",
        LoggingSeverity.INFO
    )
   
    args=ByteParams(exp_file=experiment_file,
                    model_file=model_file,
                    device=device,
                    fp16=fp16,
                    fuse=fuse)
    exp = get_exp(exp_file=args.exp_file,exp_name=args.name)
  
    #Start of ByteTracker
    output_dir = osp.join(exp.output_dir, exp.exp_name)
    os.makedirs(output_dir, exist_ok=True)

    if args.trt:
        args.device = "gpu"
    args.device = torch.device("cuda" if args.device == "gpu" else "cpu")

    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)

    model = exp.get_model().to(args.device)
    rclpy.logging._root_logger.log(
    "Model Summary: {}"+str(get_model_info(model, exp.test_size)),
    LoggingSeverity.INFO
    )
    model.eval()

    if not args.trt:
        if args.ckpt is None:
            ckpt_file = osp.join(output_dir, "best_ckpt.pth.tar")
        else:
            ckpt_file = args.ckpt
        rclpy.logging._root_logger.log(
        "YoloX checkpoint loading started",
        LoggingSeverity.INFO
        )
       
        ckpt = torch.load(ckpt_file, map_location="cpu")
        # load the model state dict
        model.load_state_dict(ckpt["model"])
        rclpy.logging._root_logger.log(
        "YoloX checkpoint loading finished",
        LoggingSeverity.INFO
        )
    if args.fuse:
        rclpy.logging._root_logger.log(
        "Fusing model",
        LoggingSeverity.INFO
        )        
        model = fuse_model(model)

    if args.fp16:
        model = model.half()  # to FP16

    if args.trt:
        assert not args.fuse, "TensorRT model is not support model fusing!"
        trt_file = osp.join(output_dir, "model_trt.pth")
        assert osp.exists(
            trt_file
        ), "TensorRT model is not found!\n Run python3 tools/trt.py first!"
        model.head.decode_in_inference = False
        decoder = model.head.decode_outputs
        rclpy.logging._root_logger.log(
        "Using TensorRT to inference",
        LoggingSeverity.INFO
        )
    else:
        trt_file = None
        decoder = None

    predictor = Predictor(model, exp, trt_file, decoder, args.device, args.fp16)


    tracker_byte = TrackerByte(predictor,exp,args)
    rclpy.spin(tracker_byte)





if __name__ == "__main__":  
    main()
