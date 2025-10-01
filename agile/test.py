#!/usr/bin/env python3
import sys
import os
import pickle
import numpy as np
import threading
import termios
import tty

# --- ROS 2 Imports ---
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

# --- MAVROS Imports ---
from mavros_msgs.msg import State, Thrust, AttitudeTarget
from mavros_msgs.srv import CommandBool, SetMode
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import Imu # Assuming you might need IMU data later


# Key bindings for control
KEY_BINDINGS = {
    'w': (1, 0.1),    # pitch rate positive
    's': (1, -0.1),   # pitch rate negative
    'd': (0, 0.1),    # roll rate positive
    'a': (0, -0.1),   # roll rate negative
    'q': (2, 0.1),    # yaw rate positive
    'e': (2, -0.1),   # yaw rate negative
    't': ('thrust', 0.1),   # thrust increase
    'r': ('thrust', -0.1),  # thrust decrease
}

def get_key(settings):
    tty.setraw(sys.stdin.fileno())
    ch1 = sys.stdin.read(1)
    if ch1 == '\x1b':  # Arrow keys start with ESC
        ch2 = sys.stdin.read(1)
        if ch2 == '[':
            ch3 = sys.stdin.read(1)
            return f'ESC[{ch3}'
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return ch1


class Mavtester(Node):
    def __init__(self):
        super().__init__('mavtester')
        
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.state_sub = self.create_subscription(State, "/mavros/state", self.state_cb, 10)
        self.pos_sub = self.create_subscription(PoseStamped, "/mavros/local_position/pose", self.pos_cb, qos_profile)
        self.vel_sub = self.create_subscription(TwistStamped, "/mavros/local_position/velocity_body", self.vel_cb, qos_profile)

        self.ctbr_pub= self.create_publisher(AttitudeTarget, '/mavros/setpoint_raw/attitude', 10)

        # --- 5. Create Service Clients ---
        self.arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        while not self.arming_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for arming service...")
        self.get_logger().info("Arming service available.")

        self.set_mode_client = self.create_client(SetMode, "/mavros/set_mode")
        while not self.set_mode_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for set_mode service...")
        self.get_logger().info("Set_mode service available.")

        # --- 6. Initialize State Variables ---
        self.state = State()
        self.local_pos = np.zeros(3)
        self.local_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.local_lin_vel = np.zeros(3)
        self.local_ang_vel = np.zeros(3)

        self.bodyrates = np.zeros(3)
        self.thrust = 0.0
        
        # Threading and control variables
        self.running = True
        self.lock = threading.Lock()
        
        # Start keyboard input thread
        self.key_thread = threading.Thread(target=self.key_loop)
        self.key_thread.daemon = True
        self.key_thread.start()
        
        self.arm_and_set_offboard()

        self.rate = 100

        self.create_timer(1/self.rate, self.control_cb)
    
    def key_loop(self):
        """Non-blocking keyboard input loop running in separate thread"""
        settings = termios.tcgetattr(sys.stdin)
        try:
            self.get_logger().info("Keyboard control started. Use w/s/a/d/q/e for rates, t/r for thrust, Ctrl+C to exit")
            while self.running:
                key = get_key(settings)
                if key in KEY_BINDINGS:
                    with self.lock:
                        min_val, max_val = -1.0, 1.0
                        axis, increment = KEY_BINDINGS[key]
                        
                        if axis == 'thrust':
                            # For thrust, use a range that makes more sense (0.0 to 1.0 or -1.0 to 1.0)
                            thrust_min, thrust_max = -1.0, 1.0
                            self.thrust = np.clip(self.thrust + increment, thrust_min, thrust_max)
                        else:
                            self.bodyrates[axis] = np.clip(self.bodyrates[axis] + increment, min_val, max_val)
                        
                        self.get_logger().info(f"Rates: [{self.bodyrates[0]:.2f}, {self.bodyrates[1]:.2f}, {self.bodyrates[2]:.2f}], Thrust: {self.thrust:.2f}")
                        
                elif key == '\x03':  # Ctrl-C
                    self.get_logger().info("Ctrl+C detected, stopping...")
                    self.running = False
        
                    break
        except Exception as e:
            self.get_logger().error(f"Error in key_loop: {e}")
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)

    def control_cb(self):
        """Timer callback to send control commands"""
        print('\n')
        
        self.get_logger().debug("Control callback triggered")
        self.get_logger().debug(f"Current Rates: {self.bodyrates}, Thrust: {self.thrust}")
        with self.lock:
            self.ctbr_send()


    def ctbr_send(self):
        msg = AttitudeTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"  # Changed from "base_footprint" to "base_link"
        
        # Set type mask to ignore orientation and use body rates
        msg.type_mask = AttitudeTarget.IGNORE_ATTITUDE
        print(self.bodyrates[0])
        # Set body rates (rad/s)
        msg.body_rate.x = self.bodyrates[0]
        msg.body_rate.y = self.bodyrates[1] 
        msg.body_rate.z = self.bodyrates[2]
        msg.thrust = self.thrust
        # Log the values we would send
        self.ctbr_pub.publish(msg)

    def arm_and_set_offboard(self):
        self.get_logger().info("Attempting to arm and set OFFBOARD mode...")
        # Arm
        arm_req = CommandBool.Request()
        arm_req.value = True
        self.arming_client.call_async(arm_req)
        # Set mode
        mode_req = SetMode.Request()
        mode_req.custom_mode = 'OFFBOARD'
        self.set_mode_client.call_async(mode_req)

    def state_cb(self, msg):
        self.state = msg
        self.get_logger().info(f"Current mode: {self.state.mode}, Armed: {self.state.armed}")

    def pos_cb(self, msg):
        self.local_pos[0] = msg.pose.position.x
        self.local_pos[1] = msg.pose.position.y
        self.local_pos[2] = msg.pose.position.z
        self.local_quat[0] = msg.pose.orientation.x
        self.local_quat[1] = msg.pose.orientation.y
        self.local_quat[2] = msg.pose.orientation.z
        self.local_quat[3] = msg.pose.orientation.w
        self.get_logger().info(f"Current Position: {self.local_pos}, Orientation (quat): {self.local_quat}")    
    
    def vel_cb(self, msg):
        self.local_lin_vel[0] = msg.twist.linear.x
        self.local_lin_vel[1] = msg.twist.linear.y
        self.local_lin_vel[2] = msg.twist.linear.z
        self.local_ang_vel[0] = msg.twist.angular.x
        self.local_ang_vel[1] = msg.twist.angular.y
        self.local_ang_vel[2] = msg.twist.angular.z
        self.get_logger().info(f"Current Linear Velocity: {self.local_lin_vel}, Angular Velocity: {self.local_ang_vel}")
    
def main(args=None):
    rclpy.init(args=args)
    mavtester_node = Mavtester()
    try:
        rclpy.spin(mavtester_node)
    except KeyboardInterrupt:
        mavtester_node.get_logger().info("Keyboard interrupt received")
    finally:
        mavtester_node.running = False
        if mavtester_node.key_thread.is_alive():
            mavtester_node.key_thread.join()
        mavtester_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
    
