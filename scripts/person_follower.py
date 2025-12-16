#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.logging import LoggingSeverity
import math


class PersonFollower(Node):
    def __init__(self):
        super().__init__('person_follower')
        
        # Subscribe to tracked person position
        self.subscription = self.create_subscription(
            PoseStamped,
            '/person_following_robot/tracked_person/position',
            self.position_callback,
            10
        )
        
        # Publisher for velocity commands
        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )
        
        # Control parameters
        self.declare_parameter('target_distance', 1.0)  # meters
        self.declare_parameter('max_linear_speed', 0.4)  # m/s
        self.declare_parameter('max_angular_speed', 1.2)  # rad/s
        self.declare_parameter('linear_kp', 0.4)  
        self.declare_parameter('linear_kd', 0.05) # Reduced from 0.37 to prevent vibration
        self.declare_parameter('angular_kp', 1.0)  
        self.declare_parameter('angular_kd', 0.1) 
        self.declare_parameter('distance_tolerance', 0.2)  
        self.declare_parameter('angle_tolerance', 0.35)  
        self.declare_parameter('timeout', 2.0)  # seconds
        
        # Get parameters
        self.target_distance = self.get_parameter('target_distance').value
        self.max_linear_speed = self.get_parameter('max_linear_speed').value
        self.max_angular_speed = self.get_parameter('max_angular_speed').value
        self.linear_kp = self.get_parameter('linear_kp').value
        self.linear_kd = self.get_parameter('linear_kd').value
        self.angular_kp = self.get_parameter('angular_kp').value
        self.angular_kd = self.get_parameter('angular_kd').value
        self.distance_tolerance = self.get_parameter('distance_tolerance').value
        self.angle_tolerance = self.get_parameter('angle_tolerance').value
        self.timeout = self.get_parameter('timeout').value
        
        # State
        self.last_position = None
        self.last_msg_time = None
        self.last_distance_error = 0.0
        self.last_angle_error = 0.0
        
        # Safety timer to stop if no updates
        self.safety_timer = self.create_timer(0.1, self.safety_check)
        
        self.get_logger().info('Person follower started with PD Control')

    def position_callback(self, msg):
        """Callback for tracked person position"""
        # Filter invalid zero readings which cause huge derivative spikes
        if msg.pose.position.z == 0.0:
            return

        self.last_position = msg
        # calculate_velocity updates last_msg_time internally if needed or we do it here
        # Doing it here ensures we have a valid dt
        
        current_time = self.get_clock().now()
        dt = 0.0
        if self.last_msg_time is not None:
             dt = (current_time - self.last_msg_time).nanoseconds / 1e9
        
        self.last_msg_time = current_time
        
        # Calculate control commands
        cmd_vel = self.calculate_velocity(msg, dt)
        
        # Publish velocity command
        self.cmd_vel_publisher.publish(cmd_vel)
    
    def calculate_velocity(self, pose_msg, dt):
        """Calculate velocity commands based on person position using PD control"""
        cmd = Twist()
        
        # Get position from camera frame
        # x = right, y = down, z = forward (camera frame)
        x = pose_msg.pose.position.x  # lateral offset
        z = pose_msg.pose.position.z  # distance forward
        
        # Calculate distance to person
        distance = math.sqrt(x**2 + z**2)
        
        # Calculate angle to person
        angle = math.atan2(x, z)
        
        # Calculate Errors
        distance_error = distance - self.target_distance
        angle_error = angle
        
        # 1. Angular Control (PD)
        # P term
        P_ang = -self.angular_kp * angle_error
        
        # D term
        D_ang = 0.0
        if dt > 0.001: # Avoid divide by zero
             D_ang = -self.angular_kd * (angle_error - self.last_angle_error) / dt
        
        # Combine
        angular_vel = P_ang + D_ang
        
        self.last_angle_error = angle_error # Update state
        
        # 2. Linear Control (PD)
        # P term
        P_lin = self.linear_kp * distance_error
        
        # D term
        D_lin = 0.0
        if dt > 0.001:
             D_lin = self.linear_kd * (distance_error - self.last_distance_error) / dt
             
        # Combine
        linear_vel = P_lin + D_lin
        
        self.last_distance_error = distance_error # Update state

        # ----------------------------------------------
        # Behavior Logic
        # ----------------------------------------------
        
        # Clamp Angular Output
        angular_vel = max(-self.max_angular_speed, min(angular_vel, self.max_angular_speed))
        
        # Logic: Priority to Rotation
        if abs(angle_error) > self.angle_tolerance:
            # Rotating in place
            cmd.angular.z = angular_vel
            cmd.linear.x = 0.0
        else:
            # Facing target, allow movement
            cmd.angular.z = angular_vel
            
            # Clamp Linear Output
            linear_vel = max(-self.max_linear_speed, min(linear_vel, self.max_linear_speed))
            
            # Deadband for linear
            if abs(distance_error) < self.distance_tolerance:
                linear_vel = 0.0
                
            cmd.linear.x = linear_vel
        
        # Log current state
        turn_dir = "Straight"
        if cmd.angular.z > 0.1: turn_dir = "Left"
        elif cmd.angular.z < -0.1: turn_dir = "Right"
        
        move_dir = "Stop"
        if cmd.linear.x > 0.05: move_dir = "Forward"
        elif cmd.linear.x < -0.05: move_dir = "Backward"
 
        self.get_logger().info(
            f'Dist: {distance:.2f}m Err:{distance_error:.2f} ({move_dir}), Angle: {math.degrees(angle):.1f}° ({turn_dir}) | '
            f'Cmd: lin={cmd.linear.x:.2f} (P:{P_lin:.2f} D:{D_lin:.2f}), ang={cmd.angular.z:.2f} (P:{P_ang:.2f} D:{D_ang:.2f})',
            throttle_duration_sec=0.5
        )
        
        return cmd
    
    def safety_check(self):
        """Stop robot if no updates received recently"""
        if self.last_msg_time is None:
            return
        
        time_since_update = (self.get_clock().now() - self.last_msg_time).nanoseconds / 1e9
        
        if time_since_update > self.timeout:
            # Stop the robot
            stop_cmd = Twist()
            self.cmd_vel_publisher.publish(stop_cmd)
            self.get_logger().warn(
                f'No person detected for {time_since_update:.1f}s - stopping robot',
                throttle_duration_sec=2.0
            )


def main(args=None):
    rclpy.logging._root_logger.log(
        'Starting person follower node...',
        LoggingSeverity.INFO
    )
    
    rclpy.init(args=args)
    
    person_follower = PersonFollower()
    
    try:
        rclpy.spin(person_follower)
    except KeyboardInterrupt:
        pass
    finally:
        # Send stop command before shutdown
        stop_cmd = Twist()
        person_follower.cmd_vel_publisher.publish(stop_cmd)
        person_follower.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
