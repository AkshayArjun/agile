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
        # Returns dummy data to satisfy the OnPolicyRunner constructor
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
        self.thrust = 0
        self.bodyrates = [0,0,0]
        
        # Main control loop timer
        timer_period = 0.01 # seconds

        # Initialize local position and orientation
        self.local_pos = np.zeros(3)
        self.local_quat = np.zeros(4)

        # Initialize local linear and angular velocity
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
        self.ctbr_pub= self.create_publisher(AttitudeTarget, '/mavros/setpoint_raw/attitude', 10)

        # Service clients
        self.arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        while not self.arming_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for arming service...")
        self.get_logger().info("Arming service available.")

        self.set_mode_client = self.create_client(SetMode, "/mavros/set_mode")
        while not self.set_mode_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for set_mode service...")
        self.get_logger().info("Set_mode service available.")

        #-------------RL_ENV INITIALIZATION ----------------
        # Load parameters
        logs = os.path.join(os.path.dirname(__file__), '..', 'logs')
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(f"{logs}/cfgs.pkl", "rb"))
        self.model = f"{logs}/agile.pt"

        # Load the trained model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float32
        #-------------RL_ENV INITIALIZATION ----------------
        self.num_envs = 1 
        self.num_obs = obs_cfg['num_obs']
        self.num_previleged_obs = None
        self.num_actions = env_cfg['num_actions']
        self.num_commands = command_cfg['num_commands']

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg
        self.obs_scales = obs_cfg['obs_scales']
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=self.dtype)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=self.dtype) 

        # ------------ ACTION VARIABLES ------------
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=self.dtype)
        self.last_actions = torch.zeros_like(self.actions)

        # ------------ OBSERVATION VARIABLES ------------
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=self.dtype)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
        self.last_base_pos = torch.zeros_like(self.base_pos)

        # ------------ LOAD THE MODEL ------------
       
        env = HoverEnv(self.num_obs, self.num_actions)
        runner = OnPolicyRunner(env, train_cfg, logs, device=self.device)
        runner.load(self.model)
        self.policy = runner.get_inference_policy(device=self.device)
        self.get_logger().info("Policy loaded successfully.")
        # -----------------------------------------

        self.timer = self.create_timer(timer_period, self.control_loop)
        time.sleep(2)  # Wait for a second to ensure everything is set

        self.arm_and_set_offboard()
    
    def control_loop(self):
        print('\n')
        self.commands = torch.tensor([0.0, 0.0, 2.0], device=self.device, dtype=self.dtype).unsqueeze(0)
        self.send_control_commands()
        # self.log_in()
        self.update_observations()
        self.compute_action()
        # self.log_out()


    def log_in(self):
        self.get_logger().info("Logging in...")
        self.get_logger().info(f"Armed: {self.armed}, Mode: {self.mode}")
        self.get_logger().info(f"Current Position: {self.local_pos}, Orientation: {self.local_quat}")
        self.get_logger().info(f"Current Linear Velocity: {self.local_lin_vel}, Angular Velocity : {self.local_ang_vel}")
        self.get_logger().info(f"Current Commands: {self.commands}")
        self.get_logger().info(f"Current Observations: {self.obs_buf}")
    
    def log_out(self):
        self.get_logger().info(f"Actions taken: {self.actions}")
        self.get_logger().info(f"Thrust: {self.thrust}, Body Rates: {self.bodyrates}")
        self.get_logger().info("Logging out...")

    def update_observations(self):
        self.last_base_pos[:] = self.base_pos[:]
        self.base_pos[0, :] = torch.tensor(self.local_pos, device=self.device, dtype=self.dtype)
        self.rel_pos = self.commands - self.last_base_pos
        self.base_quat[0, :] = torch.tensor(self.local_quat, device=self.device, dtype=self.dtype)
        self.base_lin_vel[0, :] = torch.tensor(self.local_lin_vel, device=self.device, dtype=self.dtype)
        self.base_ang_vel[0, :] = torch.tensor(self.local_ang_vel, device=self.device, dtype=self.dtype)
        self.obs_buf = torch.cat(
            [
                torch.clip(self.rel_pos * self.obs_scales["rel_pos"], -1, 1),
                self.base_quat,
                torch.clip(self.base_lin_vel * self.obs_scales["lin_vel"], -1, 1),
                torch.clip(self.base_ang_vel * self.obs_scales["ang_vel"], -1, 1),
                self.last_actions,
            ],
            axis=-1,
        )
        

    def get_observations(self):
        extras = {'observations': {}}
        return self.obs_buf, extras

    def compute_action(self):
        with torch.no_grad():
            self.actions = self.policy(self.obs_buf)
        self.last_actions[:] = self.actions

    def send_control_commands(self):
        msg = AttitudeTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"  # Changed from "base_footprint" to "base_link"
        
        # Set type mask to ignore orientation and use body rates
        msg.type_mask = AttitudeTarget.IGNORE_ATTITUDE
        msg.body_rate.x = self.actions[0,1].item()*self.max_br
        msg.body_rate.y = self.actions[0,2].item()*self.max_br
        msg.body_rate.z = self.actions[0,3].item()*self.max_br
        msg.thrust = 1.0

        print("asshguj")
        # Log the values we would send


        self.thrust = 1.0
        self.bodyrates = [self.actions[0,1].item()*self.max_br, self.actions[0,2].item()*self.max_br, self.actions[0,3].item()*self.max_br]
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
        self.current_state = msg
        self.armed = msg.armed
        self.mode = msg.mode

    def pose_cb(self, msg):
        self.local_pos[0] = msg.pose.position.x
        self.local_pos[1] = msg.pose.position.y
        self.local_pos[2] = msg.pose.position.z
        self.local_quat[0] = msg.pose.orientation.x
        self.local_quat[1] = msg.pose.orientation.y
        self.local_quat[2] = msg.pose.orientation.z
        self.local_quat[3] = msg.pose.orientation.w

    def vel_cb(self, msg):
        self.local_lin_vel[0] = msg.twist.linear.x
        self.local_lin_vel[1] = msg.twist.linear.y
        self.local_lin_vel[2] = msg.twist.linear.z
        self.local_ang_vel[0] = msg.twist.angular.x
        self.local_ang_vel[1] = msg.twist.angular.y
        self.local_ang_vel[2] = msg.twist.angular.z
  

def main(args=None):
    rclpy.init()
    Fly_cont = Fly()
    rclpy.spin(Fly_cont)
    Fly_cont.destroy_node()
    rclpy.shutdown()
    
if __name__ == '__main__':
    main()
    
