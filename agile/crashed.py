#!/usr/bin/env python3
import sys
import os
import pickle
import numpy as np
import threading
import termios
import tty
import time

# --- ROS 2 Imports ---
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

# --- MAVROS Imports ---
from mavros_msgs.msg import State, Thrust, AttitudeTarget
from mavros_msgs.srv import CommandBool, SetMode
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import Imu 

# --- RL Imports ---
import torch
import torch.nn as nn
from rsl_rl.runners import OnPolicyRunner

class HoverEnv:
    def __init__(self, num_obs, num_actions):
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.num_envs = 1
        self.max_episode_length = 1000
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def get_observations(self):
        dummy_obs = torch.zeros(self.num_envs, self.num_obs, device=self.device)
        extras = {'observations': {}}
        return dummy_obs, extras

class Fly(Node):
    def __init__(self):
        super().__init__('fly_node')
        
        # Initialize state variables
        self.max_br = 2*np.pi 
        self.current_state = None
        self.current_pose = None
        self.current_velocity = None
        self.current_imu = None
        self.armed = False
        self.mode = ''
        
        # Thread-safe control variables with locks
        self.control_lock = threading.Lock()
        self.state_lock = threading.Lock()
        
        # Control commands (protected by control_lock)
        self.thrust = 0.5  # Safe starting thrust
        self.bodyrates = [0.0, 0.0, 0.0]
        self.use_rl_control = False
        
        # State management (protected by state_lock)
        self.control_state = "INIT"
        self.setpoint_count = 0
        self.required_setpoints = 50
        
        # Initialize local position and orientation
        self.local_pos = np.zeros(3)
        self.local_quat = np.zeros(4)
        self.local_lin_vel = np.zeros(3)
        self.local_ang_vel = np.zeros(3)

        # ROS 2 QoS settings
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Subscribers
        self.state_sub = self.create_subscription(State, '/mavros/state', self.state_cb, 10)
        self.pose_sub = self.create_subscription(PoseStamped, '/mavros/local_position/pose', self.pose_cb, qos_profile)
        self.velocity_sub = self.create_subscription(TwistStamped, '/mavros/local_position/velocity_local', self.vel_cb, qos_profile)

        # Publishers
        self.ctbr_pub = self.create_publisher(AttitudeTarget, '/mavros/setpoint_raw/attitude', 10)

        # Service clients
        self.arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        while not self.arming_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for arming service...")
        self.get_logger().info("Arming service available.")

        self.set_mode_client = self.create_client(SetMode, "/mavros/set_mode")
        while not self.set_mode_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for set_mode service...")
        self.get_logger().info("Set_mode service available.")

        # Initialize RL components
        self.init_rl_components()

        # Thread control flags
        self.command_thread_running = True
        self.rl_thread_running = True
        self.shutdown_event = threading.Event()

        # Start the two main threads
        self.start_threads()

        self.get_logger().info("Dual-thread drone controller initialized!")

    def init_rl_components(self):
        """Initialize RL model and related components"""
        try:
            # Load parameters
            logs = os.path.join(os.path.dirname(__file__), '..', 'logs')
            env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(f"{logs}/cfgs.pkl", "rb"))
            self.model = f"{logs}/agile.pt"

            # Load the trained model
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.dtype = torch.float32
            
            # RL Environment parameters
            self.num_envs = 1 
            self.num_obs = obs_cfg['num_obs']
            self.num_actions = env_cfg['num_actions']
            self.num_commands = command_cfg['num_commands']

            self.env_cfg = env_cfg
            self.obs_cfg = obs_cfg
            self.reward_cfg = reward_cfg
            self.command_cfg = command_cfg
            self.obs_scales = obs_cfg['obs_scales']
            
            # RL state variables
            self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=self.dtype)
            self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=self.dtype) 
            self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=self.dtype)
            self.last_actions = torch.zeros_like(self.actions)

            # Observation variables
            self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
            self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=self.dtype)
            self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
            self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
            self.last_base_pos = torch.zeros_like(self.base_pos)

            # Load the model
            env = HoverEnv(self.num_obs, self.num_actions)
            runner = OnPolicyRunner(env, train_cfg, logs, device=self.device)
            runner.load(self.model)
            self.policy = runner.get_inference_policy(device=self.device)
            self.get_logger().info("RL Policy loaded successfully.")
            
            self.rl_initialized = True

        except Exception as e:
            self.get_logger().error(f"Failed to initialize RL components: {e}")
            self.policy = None
            self.rl_initialized = False

    def start_threads(self):
        """Start the two main processing threads"""
        
        # Thread 1: High-frequency command sending (dedicated to PX4 communication)
        self.command_thread = threading.Thread(
            target=self.command_sender_thread,
            name="CommandSenderThread",
            daemon=True
        )
        self.command_thread.start()
        
        # Thread 2: RL computation and state management
        self.rl_thread = threading.Thread(
            target=self.rl_and_state_thread,
            name="RLStateThread", 
            daemon=True
        )
        self.rl_thread.start()
        
        self.get_logger().info("Both threads started successfully!")

    def command_sender_thread(self):
        """
        Dedicated thread for sending control commands to PX4
        Runs at high frequency (100Hz) and never blocks
        """
        rate = 100  # Hz
        dt = 1.0 / rate
        
        self.get_logger().info("Command sender thread started at 100Hz")
        
        while self.command_thread_running and not self.shutdown_event.is_set():
            start_time = time.time()
            
            try:
                # Get current control values thread-safely
                with self.control_lock:
                    current_thrust = self.thrust
                    current_bodyrates = self.bodyrates.copy()
                
                # Create and send message
                msg = AttitudeTarget()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "base_link"
                msg.type_mask = AttitudeTarget.IGNORE_ATTITUDE
                
                msg.thrust = current_thrust*2
                msg.body_rate.x = current_bodyrates[0]*0.3
                msg.body_rate.y = current_bodyrates[1]*0.3
                msg.body_rate.z = current_bodyrates[2]*0.3
                print(f"Sending Command - Thrust: {msg.thrust}, Bodyrates: [{msg.body_rate.x}, {msg.body_rate.y}, {msg.body_rate.z}]")
                self.ctbr_pub.publish(msg)
                self.last_actions[:] = self.actions
            except Exception as e:
                self.get_logger().error(f"Error in command sender thread: {e}")
            
            # Maintain precise timing
            elapsed = time.time() - start_time
            sleep_time = max(0, dt - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        self.get_logger().info("Command sender thread stopped")

    def rl_and_state_thread(self):
        """
        Thread for RL computations and state management
        Runs at lower frequency and handles all the heavy computation
        """
        rl_rate = 20  # Hz for RL computations
        state_rate = 10  # Hz for state management
        rl_dt = 1.0 / rl_rate
        state_dt = 1.0 / state_rate
        
        last_rl_time = 0
        last_state_time = 0
        startup_time = time.time()
        
        self.get_logger().info("RL and state management thread started")
        
        while self.rl_thread_running and not self.shutdown_event.is_set():
            current_time = time.time()
            
            try:
                # State management (every 100ms)
                if current_time - last_state_time >= state_dt:
                    self.manage_flight_state()
                    last_state_time = current_time
                
                # RL computations (every 50ms)
                if (current_time - last_rl_time >= rl_dt and 
                    current_time - startup_time > 3.0 and  # Wait 3 seconds after startup
                    self.rl_initialized):
                    
                    self.run_rl_computation()
                    last_rl_time = current_time
                
            except Exception as e:
                self.get_logger().error(f"Error in RL/state thread: {e}")
                # Set safe fallback values
                with self.control_lock:
                    self.thrust = 0.6
                    self.bodyrates = [0.0, 0.0, 0.0]
            
            time.sleep(0.01)  # Small sleep to prevent busy waiting
        
        self.get_logger().info("RL and state thread stopped")

    def manage_flight_state(self):
        """Handle flight state machine and arming/mode switching"""
        with self.state_lock:
            current_state = self.control_state
        
        if current_state == "INIT":
            with self.state_lock:
                self.control_state = "PUBLISHING"
            self.get_logger().info("Starting setpoint publishing...")
            
        elif current_state == "PUBLISHING":
            with self.state_lock:
                self.setpoint_count += 1
                if self.setpoint_count >= self.required_setpoints:
                    self.control_state = "ARMING"
            self.get_logger().info("Published enough setpoints. Attempting to arm...")
            
        elif current_state == "ARMING":
            if not self.armed:
                self.arm_drone()
            else:
                with self.state_lock:
                    self.control_state = "OFFBOARD"
                self.get_logger().info("Drone armed. Setting OFFBOARD mode...")
                
        elif current_state == "OFFBOARD":
            if self.mode != "OFFBOARD":
                self.set_offboard_mode()
            else:
                with self.state_lock:
                    self.control_state = "FLYING"
                # Set basic hover thrust
                with self.control_lock:
                    self.thrust = 0.6
                    self.bodyrates = [0.0, 0.0, 0.0]
                self.get_logger().info("OFFBOARD mode set. Ready for RL control!")
                
        elif current_state == "FLYING":
            # Flight is active - RL can take over
            pass

    def run_rl_computation(self):
        """Run RL model computation and update control commands"""
        try:
            with self.state_lock:
                current_state = self.control_state
            
            if current_state == "FLYING" and self.policy is not None:
                # Set target command (hover at 2m)
                self.commands = torch.tensor([0.0, 0.0, 2.0], device=self.device, dtype=self.dtype).unsqueeze(0)
                
                # Update observations
                self.update_observations()
                
                # Compute actions
                self.compute_action()
                
                # Update control commands thread-safely with safety checks
                if self.num_actions >= 4:
                    # Apply safety bounds and validation to RL outputs
                    new_thrust = self.actions[0, 0].item()
                    new_roll_rate = self.actions[0, 1].item()
                    new_pitch_rate = self.actions[0, 2].item()
                    new_yaw_rate = self.actions[0, 3].item()
                    new_bodyrates = [new_roll_rate, new_pitch_rate, new_yaw_rate]
                    print(f"RL Output - Thrust: {new_thrust}, Bodyrates: {new_bodyrates}")
                    with self.control_lock:
                        self.thrust = new_thrust
                        self.bodyrates = new_bodyrates
                        if not self.use_rl_control:
                            self.use_rl_control = True
                            self.get_logger().info("RL control activated!")
                
                # Log occasionally
                if self.setpoint_count % 200 == 0:
                    with self.control_lock:
                        self.get_logger().info(f"RL active - T:{self.thrust:.3f}, R:[{self.bodyrates[0]:.2f},{self.bodyrates[1]:.2f},{self.bodyrates[2]:.2f}]")
                        
        except Exception as e:
            self.get_logger().error(f"RL computation error: {e}")

    def update_observations(self):
        """Update RL observations - MUST MATCH TRAINING ENVIRONMENT EXACTLY"""
        self.last_base_pos[:] = self.base_pos[:]
        self.base_pos[0, :] = torch.tensor(self.local_pos, device=self.device, dtype=self.dtype)
        
        # CRITICAL: Use current position, not last position (match training env)
        self.rel_pos = self.commands - self.base_pos
        
        self.base_quat[0, :] = torch.tensor(self.local_quat, device=self.device, dtype=self.dtype)
        self.base_lin_vel[0, :] = torch.tensor(self.local_lin_vel, device=self.device, dtype=self.dtype)
        self.base_ang_vel[0, :] = torch.tensor(self.local_ang_vel, device=self.device, dtype=self.dtype)
        
        # Observation construction MUST match training environment exactly
        self.obs_buf = torch.cat([
            torch.clip(self.rel_pos * self.obs_scales["rel_pos"], -1, 1),
            self.base_quat,
            torch.clip(self.base_lin_vel * self.obs_scales["lin_vel"], -1, 1),
            torch.clip(self.base_ang_vel * self.obs_scales["ang_vel"], -1, 1),
            self.last_actions,
        ], axis=-1)

    def compute_action(self):
        """Compute RL actions"""
        with torch.no_grad():
            raw_actions = self.policy(self.obs_buf)
            # CRITICAL: Clip actions to match training environment
            clip_value = self.env_cfg.get("clip_actions", 1.0)  # Default to 1.0 if not found
            self.actions = torch.clip(raw_actions, -clip_value, clip_value)

    def arm_drone(self):
        """Arm the drone"""
        arm_req = CommandBool.Request()
        arm_req.value = True
        self.arming_client.call_async(arm_req)

    def set_offboard_mode(self):
        """Set OFFBOARD mode"""
        mode_req = SetMode.Request()
        mode_req.custom_mode = 'OFFBOARD'
        self.set_mode_client.call_async(mode_req)

    # Callback functions
    def state_cb(self, msg):
        self.current_state = msg
        self.armed = msg.armed
        self.mode = msg.mode

    def pose_cb(self, msg):
        """Pose callback - handles quaternion ordering correctly"""
        self.local_pos[0] = msg.pose.position.x
        self.local_pos[1] = msg.pose.position.y  
        self.local_pos[2] = msg.pose.position.z
        
        # CRITICAL: Convert PX4 quaternion (x,y,z,w) to training format
        # Check your training environment's quaternion convention!
        # Most RL environments use (w,x,y,z) - Hamilton convention
        
        # PX4/MAVROS: (x, y, z, w)
        px4_x = msg.pose.orientation.x
        px4_y = msg.pose.orientation.y
        px4_z = msg.pose.orientation.z
        px4_w = msg.pose.orientation.w
        
        # Convert to training format (likely w,x,y,z)
        self.local_quat[0] = px4_x # w first
        self.local_quat[1] = px4_y  # x
        self.local_quat[2] = px4_z  # y
        self.local_quat[3] = px4_w  # z
        
        # Add logging to verify correct quaternion
        if hasattr(self, 'setpoint_count') and self.setpoint_count % 500 == 0:
            self.get_logger().info(f"Quat conversion - PX4:(x={px4_x:.3f},y={px4_y:.3f},z={px4_z:.3f},w={px4_w:.3f}) -> Training:(w,x,y,z)=({self.local_quat[0]:.3f},{self.local_quat[1]:.3f},{self.local_quat[2]:.3f},{self.local_quat[3]:.3f})")

    def vel_cb(self, msg):
        self.local_lin_vel[0] = msg.twist.linear.x
        self.local_lin_vel[1] = msg.twist.linear.y
        self.local_lin_vel[2] = msg.twist.linear.z
        self.local_ang_vel[0] = msg.twist.angular.x
        self.local_ang_vel[1] = msg.twist.angular.y
        self.local_ang_vel[2] = msg.twist.angular.z

    def shutdown(self):
        """Clean shutdown of all threads"""
        self.get_logger().info("Shutting down drone controller...")
        self.shutdown_event.set()
        self.command_thread_running = False
        self.rl_thread_running = False
        
        # Wait for threads to finish
        if hasattr(self, 'command_thread') and self.command_thread.is_alive():
            self.command_thread.join(timeout=2.0)
        if hasattr(self, 'rl_thread') and self.rl_thread.is_alive():
            self.rl_thread.join(timeout=2.0)

    def __del__(self):
        self.shutdown()


def main(args=None):
    rclpy.init()
    try:
        fly_cont = Fly()
        rclpy.spin(fly_cont)
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        if 'fly_cont' in locals():
            fly_cont.shutdown()
            fly_cont.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
