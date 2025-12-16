# Person Following Robot - Usage Guide

## ✅ Complete System Overview

The person following robot system consists of 4 nodes:

1. **tf_static_transformer** - Publishes coordinate frame transforms
2. **aruco_detector** - (Currently unused but kept for compatibility)
3. **person_tracker** - Detects and tracks the first person seen
4. **person_follower** - Controls robot to follow the tracked person

## 🚀 Quick Start

### 1. Launch Camera (With Depth Alignment found!)
This is critical for accurate distance measurement.
```bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
```

### 2. Launch Person Tracking (Detection + Tracking Only)
```bash
cd ~/Documents/Github/person_following_robot
source install/setup.bash
ros2 launch person_following_robot follow_person.launch.py
```

### 3. Launch Person Follower (Optional - For Autonomous Following)
In a **separate terminal**:
```bash
cd ~/Documents/Github/person_following_robot
source install/setup.bash
ros2 run person_following_robot person_follower.py
```

> **Note**: Step 3 is optional. You can run just the tracking without autonomous following, or run the follower when you're ready to enable autonomous movement.

## 📊 Monitoring

### View Tracking Visualization
```bash
# Option 1: Using rqt_image_view
ros2 run rqt_image_view rqt_image_view
# Then select: /person_following_robot/tracked_person/visualization

# Option 2: Using RViz2
rviz2
# Add Image display and select the visualization topic
```

### Monitor Person Position
```bash
ros2 topic echo /person_following_robot/tracked_person/position
```

### Monitor Velocity Commands
```bash
ros2 topic echo /cmd_vel
```

## ⚙️ Configuration Parameters

You can adjust the person follower behavior by setting parameters:

```bash
ros2 run person_following_robot person_follower.py --ros-args \
  -p target_distance:=2.0 \
  -p max_linear_speed:=0.8 \
  -p max_angular_speed:=1.0 \
  -p linear_kp:=0.6 \
  -p angular_kp:=2.5
```

### Available Parameters:

- **target_distance** (default: 1.5m) - Desired distance from person
- **max_linear_speed** (default: 0.2 m/s) - Maximum forward/backward speed
- **max_angular_speed** (default: 0.8 rad/s) - Maximum rotation speed
- **linear_kp** (default: 0.5) - Proportional gain for distance control
- **angular_kp** (default: 2.0) - Proportional gain for angle control
- **distance_tolerance** (default: 0.2m) - Stop zone around target distance
- **angle_tolerance** (default: 0.1 rad ~5.7°) - Dead zone for rotation
- **timeout** (default: 2.0s) - Stop robot if no person detected for this long

## 🎯 How It Works

1. **Person Detection**: YOLOX model detects people in camera feed (running on GPU)
2. **Person Tracking**: ByteTrack maintains IDs across frames
3. **First Person Selection**: Automatically locks onto first person detected
4. **Distance Calculation**: Uses depth data to get 3D position
5. **Control**: Proportional controller maintains target distance and centers person
6. **Safety**: Stops if person not detected for 2 seconds

## 🔧 Troubleshooting

### Robot doesn't move
- Check if `cmd_vel` topic is correct for your robot
- Verify robot motors are enabled
- Check velocity command limits are appropriate

### "Waiting for depth data" message
- Ensure RealSense depth stream is enabled
- Check topic remapping in launch file
- Verify depth camera is working: `ros2 topic hz /camera/camera/depth/image_rect_raw`

### Person tracking lost frequently
- Adjust lighting conditions
- Reduce `max_linear_speed` and `max_angular_speed`
- Increase `timeout` parameter

### Robot oscillates
- Reduce `linear_kp` and `angular_kp` gains
- Increase `distance_tolerance` and `angle_tolerance`

## 📝 Topics

### Subscribed:
- `/person_following_robot/tracked_person/position` (PoseStamped)

### Published:
- `/cmd_vel` (Twist)
- `/person_following_robot/tracked_person/visualization` (Image)

## 🎮 Control Behavior

The robot will:
- ✅ Move forward if person is too far (> target_distance + tolerance)
- ✅ Move backward if person is too close (< target_distance - tolerance)
- ✅ Rotate to keep person centered in view
- ✅ Stop when person is at target distance
- ✅ Stop rotating when person is centered
- ⚠️ Stop completely if no person detected for 2 seconds

## 🚨 Safety Notes

- Always test in a safe, open area first
- Keep emergency stop ready
- Adjust speed limits based on your environment
- Monitor the robot during operation
- The robot will stop if tracking is lost

## 🔥 GPU Acceleration

The system runs YOLOX inference on NVIDIA Orin GPU for real-time performance:
- PyTorch 2.5.0 (NVIDIA build)
- CUDA 12.6
- FP16 precision enabled
- ~30 FPS tracking performance
