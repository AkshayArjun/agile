#!/usr/bin/env python3
import sys
import os
import pickle
import time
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
from sensor_msgs.msg import Imu 

# --- RL Imports ---
import torch
import torch.nn as nn

class Fly(Node):
    def __init__(self):
        super().__init__('fly_node')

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
        print(obs_cfg)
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
        self.get_logger().info(f"Loading model from {logs}/agile.pt")
        if not self._load_policy():
            self.get_logger().error("Failed to load policy!")
            return
    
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
        self.state_sub = self.create_subscription(State, '/mavros/state', self.state_cb, qos_profile)
        self.pose_sub = self.create_subscription(PoseStamped, '/mavros/local_position/pose', self.pose_cb, qos_profile)
        self.velocity_sub = self.create_subscription(TwistStamped, '/mavros/local_position/velocity_local', self.vel_cb, qos_profile)
        
        # Publishers
        self.ctbr_pub= self.create_publisher(AttitudeTarget, '/mavros/setpoint_raw/attitude', 10)

        # Service clients
        self.arming_client = self.create_client(CommandBool, 'mavros/cmd/arming')
        self.set_mode_client = self.create_client(SetMode, 'mavros/set_mode')

        # Main control loop timer
        timer_period = 0.01  # seconds
        self.timer = self.create_timer(timer_period, self.control_loop)
        time.sleep(2.0)
        self.arm_and_set_offboard()
    
    def control_loop(self):
        print('\n')
        self.commands = torch.tensor([0.0, 0.0, 2.0], device=self.device, dtype=self.dtype).unsqueeze(0)
        self.log_in()
        self.compute_action()
        self.send_control_commands()
        self.update_observations()
        self.log_out()
        print('\n')

    def log_in(self):
        self.get_logger().info("Logging in...")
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
        self.last_actions[:] = self.actions[:]
    
    def compute_action(self):
        if self.obs_buf.shape[0] != self.num_obs:
            self.get_logger().error(f"Expected 40-dimensional obs, got {self.obs_buf.shape[0]}")
            return np.zeros(8)

        with torch.no_grad():
            # Convert to torch tensor (obs is 40D - correct for the trained model)
            obs_tensor = torch.FloatTensor(self.obs_buf).to(self.device).unsqueeze(0)  # Add batch dim: (1, 40)
            # Forward pass through policy network
            self.actions = self.policy_net(obs_tensor)

    def send_control_commands(self):
        msg = AttitudeTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"  # Changed from "base_footprint" to "base_link"
        
        # Set type mask to ignore orientation and use body rates
        msg.type_mask = AttitudeTarget.IGNORE_ATTITUDE
        
        # Set body rates (rad/s)    
        self.get_logger().warn(f"Current Actions: {self.actions[0,1]/self.max_br}")
        msg.body_rate.x = self.actions[0,1].item()*self.max_br
        msg.body_rate.y = self.actions[0,2].item()*self.max_br
        msg.body_rate.z = self.actions[0,3].item()*self.max_br
        msg.thrust = self.actions[0,0].item()
        # Log the values we would send
        self.thrust = self.actions[0,0].item()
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
        self.get_logger().info(f"Current Linear Velocity: {self.local_lin_vel}, Angular Velocity: {self.local_ang_vel}")
    def _load_policy(self):
        try:
            model_path = self.model
            self.get_logger().info(f"Loading model from {model_path}")
            self.policy_net, _  = self._create_policy_from_checkpoint(model_path)
            self.get_logger().info("Policy loaded successfully.")
            return True
        
        except Exception as e:
            self.get_logger().error(f"Error loading policy: {e}")
            return False 
    def _create_policy_from_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model_state = checkpoint['model_state_dict']

        actor_layers = {}
        for key in model_state.keys():
            if key.startswith('actor.') and 'weight' in key:
                parts = key.split('.')
                if len(parts) >= 3:
                    layer_idx = int(parts[1])
                    if layer_idx not in actor_layers:
                        actor_layers[layer_idx] = {}
                    actor_layers[layer_idx]['weight_shape'] = model_state[key].shape
                    actor_layers[layer_idx]['weight_key'] = key

                    # Find corresponding bias
                    bias_key = key.replace('weight', 'bias')
                    if bias_key in model_state:
                        actor_layers[layer_idx]['bias_shape'] = model_state[bias_key].shape
                        actor_layers[layer_idx]['bias_key'] = bias_key

        # Sort layers by index
        sorted_layers = sorted(actor_layers.keys())

        # Build network architecture
        network_layers = []

        for i, layer_idx in enumerate(sorted_layers):
            layer_info = actor_layers[layer_idx]
            weight_shape = layer_info['weight_shape']

            # Create linear layer
            linear_layer = nn.Linear(weight_shape[1], weight_shape[0])
            network_layers.append(linear_layer)

            # Add activation for all layers except the last one
            if i < len(sorted_layers) - 1:
                network_layers.append(nn.ELU())

        # Create the network
        policy_net = nn.Sequential(*network_layers).to(self.device)

        # Load weights
        policy_state_dict = {}

        for i, layer_idx in enumerate(sorted_layers):
            layer_info = actor_layers[layer_idx]

            # Map to sequential layer indices (0, 2, 4, ...)
            sequential_idx = i * 2  # Account for activation layers

            policy_state_dict[f'{sequential_idx}.weight'] = model_state[layer_info['weight_key']]
            policy_state_dict[f'{sequential_idx}.bias'] = model_state[layer_info['bias_key']]

        # Load the state dict
        policy_net.load_state_dict(policy_state_dict)
        policy_net.eval()

        # Print network info
        first_layer_info = actor_layers[sorted_layers[0]]
        input_dim = first_layer_info['weight_shape'][1]
        output_dim = actor_layers[sorted_layers[-1]]['weight_shape'][0]

        self.get_logger().info(f"Policy network created:")
        self.get_logger().info(f"Input dimensions: {input_dim} (should match 40 obs)")
        self.get_logger().info(f"Output dimensions: {output_dim} (should match 8 actions)")
        for i, layer_idx in enumerate(sorted_layers):
            layer_info = actor_layers[layer_idx]
            weight_shape = layer_info['weight_shape']
            self.get_logger().info(f"   Layer {i}: {weight_shape[1]} → {weight_shape[0]}")

        return policy_net, checkpoint

def main(args=None):
    rclpy.init()
    Fly_cont = Fly()
    rclpy.spin(Fly_cont)
    Fly_cont.destroy_node()
    rclpy.shutdown()
    
if __name__ == '__main__':
    main()
    
