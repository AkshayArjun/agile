#!/usr/bin/env python3
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy


from std_msgs.msg import *
from sensor_msgs.msg import Imu, JointState
from geometry_msgs.msg import Point, PoseStamped, TwistStamped, Accel, Vector3
from nav_msgs.msg import Odometry
from trajectory_msgs.msg import MultiDOFJointTrajectory as Mdjt
from mavros_msgs.msg import *
from mavros_msgs.srv import *

from tf_transformations import euler_from_quaternion, quaternion_from_euler, quaternion_from_matrix
import numpy as np
import time
import os

import torch
import pickle
import os
from importlib import metadata

try:
    try:
        if metadata.version("rsl-rl"):
            raise ImportError
    except metadata.PackageNotFoundError:
        if metadata.version("rsl-rl-lib") != "2.2.4":
            raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Please uninstall 'rsl_rl' and install 'rsl-rl-lib==2.2.4'.") from e
from rsl_rl.runners import OnPolicyRunner

class DummyHoverEnv:
    def __init__(self, num_obs, num_actions):
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.num_envs = 1  # We are only controlling one drone
        self.max_episode_length = 1000

class OffboardControllerNode(Node):
    def __init__(self, exp_name, ckpt):
        super().__init__('offb_node_py')

        qos_profile_sensor_data = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pre_time = self.get_clock().now().nanoseconds / 1e9
        self.takeoff_altitude = 3.0


        self.armed = False
        # Internal state
        self.current_state = State()
        self.current_target = PoseStamped()
        self.roll = self.pitch = self.yaw = 0.0
        self.allow_setpoints = False
        self.points_array = np.empty((0, 2))

        self.state = State()
        self.cur_pose = PoseStamped()
        self.cur_vel = TwistStamped()
        self.imu = Imu()
        self.sp = PoseStamped() # Setpoint
        self.sp.pose.position.x = 0.0
        self.sp.pose.position.y = 0.0

        self.sp.pose.position.z = self.takeoff_altitude
        self.local_pos = Point(0.0, 0.0, self.takeoff_altitude)
        self.local_quat = np.array([0.0, 0.0, 0.0, 1.0])

        self.desVel = np.zeros(3)
        self.desAcc = np.zeros(3)

        self.att_cmd = PoseStamped()
        self.thrust_cmd = Thrust()
       
         # Controller parameters
        self.pre_time = self.get_clock().now().nanoseconds / 1e9
        self.M = 0.45
        self.gravity = np.array([0, 0, 9.8])
        self.max_th = 12.0
        self.max_throttle = 0.96
        self.norm_thrust_const = 0.06

         #holding drone at low altitude (24/10/24)
        self.Kp0 = np.array([1.0, 1.0, 1.0])
        self.Kp1 = np.array([2.0, 2.0, 1.0])
        self.Lam = np.array([2.0, 2.0, 4.5]) #Change 1
        self.Phi = np.array([1.5, 1.5, 1.2]) #change January
        self.alpha_0 = np.array([1,1,1])
        self.alpha_1 = np.array([3,3,3])
        self.alpha_m = 0.05 #Change 3
        self.v = 0.1  

        # Publishers and Subscribers
        self.create_subscription(State, "/mavros/state", self.state_cb, 10)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose", self.pos_cb, qos_profile_sensor_data)
        self.create_subscription(Mdjt, "/command/trajectory", self.multiDoF_cb, 10)
        self.create_subscription(Odometry, "/mavros/local_position/odom", self.odom_cb, qos_profile_sensor_data)
        self.create_subscription(Imu, "/mavros/imu/data", self.acc_cb, qos_profile_sensor_data)

        self.local_pos_pub = self.create_publisher(PoseStamped, "/mavros/setpoint_position/local", 10)
        self.att_pub = self.create_publisher(PoseStamped, '/mavros/setpoint_raw/attitude', 10)
        self.thrust_pub = self.create_publisher(Thrust, '/mavros/setpoint_raw/attitude', 10)

        # Service clients
        self.arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        self.set_mode_client = self.create_client(SetMode, "/mavros/set_mode")
        self.set_takeoff_client = self.create_client(CommandTOL, "/mavros/cmd/takeoff")

        # Wait for service clients
        while not self.arming_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for arming service...")
        self.get_logger().info("Arming service available.")
        while not self.set_mode_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for set_mode service...")
        self.get_logger().info("Set_mode service available.")
        while not self.set_takeoff_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for takeoff service...")
        self.get_logger().info("Takeoff service available.")


        # Timer for control loop
        self.rate_hz = 100
        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_loop)
        self.initialization_counter = 0
        self.last_req = self.get_clock().now()

        self.num_observations = 12
        self.num_actions = 4
        self.observations = torch.zeros((1, self.num_observations)), device = ''
        self.actions = torch.zeros((1, self.num_actions))


    def control_loop(self):

        pass

    def service_response_callback(self, future):
        try:
            response = future.result()
            if response.success:
                self.get_logger().info("Takeoff successful.")
            else:
                self.get_logger().info("Takeoff failed.")
        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")
     
    def setTakeoff(self):
        TOL_request = CommandTOL.Request()
        TOL_request.altitude = 1.0

        TOL_future = self.set_takeoff_client.call_async(TOL_request)
        rclpy.spin_until_future_complete(self, TOL_future)
        TOL_future.add_done_callback(self.service_response_callback)

    def setArm(self):
        ARM_request = CommandBool.Request()
        ARM_request.value = True

        ARM_future = self.arming_client.call_async(ARM_request)
        rclpy.spin_until_future_complete(self, ARM_future)
        ARM_future.add_done_callback(self.service_response_callback)

    def setDisarm(self):
        ARM_request = CommandBool.Request()
        ARM_request.value = False

        ARM_future = self.arming_client.call_async(ARM_request)
        rclpy.spin_until_future_complete(self, ARM_future)
        ARM_future.add_done_callback(self.service_response_callback)

    def setStabilizedMode(self):
        FM_request = SetMode.Request()
        FM_request.custom_mode = 'STABILIZED'

        FM_future = self.set_mode_client.call_async(FM_request)
        rclpy.spin_until_future_complete(self, FM_future)
        FM_future.add_done_callback(self.service_response_callback)

    def setOffboardMode(self):
        FM_request = SetMode.Request()
        FM_request.custom_mode = 'OFFBOARD'

        FM_future = self.set_mode_client.call_async(FM_request)
        rclpy.spin_until_future_complete(self, FM_future)
        FM_future.add_done_callback(self.service_response_callback)

    def multiDoF_cb(self, msg):
        # print("multiDoFCb")
        pt = msg.points[0]
        #print(pt.transforms[0].translation.x)
        self.sp.pose.position.x = pt.transforms[0].translation.x
        self.sp.pose.position.y = pt.transforms[0].translation.y
        self.sp.pose.position.z = pt.transforms[0].translation.z
        # self.sp.pose.position.z = self.ALT_SP
        self.desVel = np.array([pt.velocities[0].linear.x, pt.velocities[0].linear.y, pt.velocities[0].linear.z])
        self.desAcc = np.array([pt.accelerations[0].linear.x, pt.accelerations[0].linear.y, pt.accelerations[0].linear.z])
                   
        self.desAngVel = np.array([pt.velocities[0].angular.x, pt.velocities[0].angular.y, pt.velocities[0].angular.z])
        self.desAngAcc = np.array([pt.accelerations[0].angular.x, pt.accelerations[0].angular.y, pt.accelerations[0].angular.z]) 
    ## local position callback
    def pos_cb(self, msg):
        self.local_pos.x = msg.pose.position.x
        self.local_pos.y = msg.pose.position.y
        self.local_pos.z = msg.pose.position.z
        self.local_quat[0] = msg.pose.orientation.x
        self.local_quat[1] = msg.pose.orientation.y
        self.local_quat[2] = msg.pose.orientation.z
        self.local_quat[3] = msg.pose.orientation.w
    ## Drone State callback
    def state_cb(self, msg):
        self.state = msg
    ## Update setpoint message
    def updateSp(self):
        self.sp.pose.position.x = self.local_pos.x
        self.sp.pose.position.y = self.local_pos.y
        # self.sp.position.z = self.local_pos.z

    def odom_cb(self, msg):
        self.cur_pose.pose.position.x = msg.pose.pose.position.x
        self.cur_pose.pose.position.y = msg.pose.pose.position.y
        self.cur_pose.pose.position.z = msg.pose.pose.position.z

        self.cur_pose.pose.orientation.w = msg.pose.pose.orientation.w
        self.cur_pose.pose.orientation.x = msg.pose.pose.orientation.x
        self.cur_pose.pose.orientation.y = msg.pose.pose.orientation.y
        self.cur_pose.pose.orientation.z = msg.pose.pose.orientation.z

        self.cur_vel.twist.linear.x = msg.twist.twist.linear.x
        self.cur_vel.twist.linear.y = msg.twist.twist.linear.y
        self.cur_vel.twist.linear.z = msg.twist.twist.linear.z

        self.cur_vel.twist.angular.x = msg.twist.twist.angular.x
        self.cur_vel.twist.angular.y = msg.twist.twist.angular.y
        self.cur_vel.twist.angular.z = msg.twist.twist.angular.z

    def acc_cb(self,msg):
        self.imu.orientation.w = msg.orientation.w
        self.imu.orientation.x = msg.orientation.x
        self.imu.orientation.y = msg.orientation.y
        self.imu.orientation.z = msg.orientation.z

        self.imu.angular_velocity.x = msg.angular_velocity.x
        self.imu.angular_velocity.y = msg.angular_velocity.y
        self.imu.angular_velocity.z = msg.angular_velocity.z

        self.imu.linear_acceleration.x = msg.linear_acceleration.x
        self.imu.linear_acceleration.y = msg.linear_acceleration.y
        self.imu.linear_acceleration.z = msg.linear_acceleration.z

    def accAng(self,msg):
        self.acc.linear_acc.x = msg.linear.x
        self.acc.linear_acc.y = msg.linear.y
        self.acc.linear_acc.z = msg.linear.z

        self.acc.angular_acc.x = msg.angular.x
        self.acc.angular_acc.y = msg.angular.y
        self.acc.angular_acc.z = msg.angular.z

    def vector2Arrays(self, vector):        
        return np.array([vector.x, vector.y, vector.z])

    def vector3Arrays(self, vector):        
        return np.array([vector.x, vector.y, vector.z , vector.w])

    def array2Vector3(self, array, vector):
        vector.x = array[0]
        vector.y = array[1]
        vector.z = array[2]

    def array2Vector4(self, array, vector):
        vector.x = array[0]
        vector.y = array[1]
        vector.z = array[2]
        vector.w = array[3]

    def sigmoid(self, s, v):
        if np.absolute(s) > v:
            return s/np.absolute(s)
        else:
            return s/v

    def pi_2_pi(self, angle):
        while(angle > np.pi):
            angle = angle - 2.0 * np.pi
        while(angle < -np.pi):
            angle = angle + 2.0 * np.pi
        return angle

    def th_des(self):
        dt = rclpy.get_time().nanoseconds / 1e9 - self.pre_time
        self.pre_time = self.pre_time + dt
        if dt > 0.04:
            dt = 0.04

        curPos = self.vector2Arrays(self.cur_pose.pose.position)
        desPos = self.vector2Arrays(self.sp.pose.position)
        curVel = self.vector2Arrays(self.cur_vel.twist.linear)

        curor = self.vector3Arrays(self.cur_pose.pose.orientation)
        curAcc = self.vector2Arrays(self.imu.linear_acceleration)

        errPos = curPos - desPos
        errVel = curVel - self.desVel
        sv = errVel + np.multiply(self.Phi, errPos)
        #print(errPos)
        #print("------------------")

        if self.armed:
            self.Kp0 += (sv - np.multiply(self.alpha_0, self.Kp0))*dt
            self.Kp1 += (sv - np.multiply(self.alpha_1, self.Kp1))*dt
            self.Kp0 = np.maximum(self.Kp0, 0.0001*np.ones(3))
            self.Kp1 = np.maximum(self.Kp1, 0.0001*np.ones(3))
            self.M += (-sv[2] - self.alpha_m*self.M)*dt
            self.M = np.maximum(self.M, 0.1)
            # print(self.M)

        Rho = self.Kp0 + self.Kp1*errPos

        delTau = np.zeros(3)
        delTau[0] = Rho[0]*self.sigmoid(sv[0],self.v)
        delTau[1] = Rho[1]*self.sigmoid(sv[1],self.v)
        delTau[2] = Rho[2]*self.sigmoid(sv[2],self.v)

        # des_th = self.M*self.gravity

        des_th = -np.multiply(self.Lam, sv) + self.M*self.gravity

        print("PD: ", -np.multiply(self.Lam, sv))

        print("mg: ", self.M*self.gravity)

        self.array2Vector3(curPos, self.data_out.curpos)
        self.array2Vector3(desPos, self.data_out.despos)
        
        self.array2Vector3(curVel, self.data_out.curvel)
        self.array2Vector3(self.desVel, self.data_out.desvel)

        self.array2Vector3(self.desAcc, self.data_out.desacc) #Desired Acceleration
        self.array2Vector3(curAcc, self.data_out.curacc) #Desired Acceleration

        self.array2Vector3(errPos, self.data_out.poserr)
        self.array2Vector3(errVel, self.data_out.velerr)


        self.array2Vector4(curor , self.data_out.curor)  #Current Orientation

        ## DesOr is in Geocon


        if np.linalg.norm(des_th) > self.max_th:
            des_th = (self.max_th/np.linalg.norm(des_th))*des_th

        return des_th

    def acc2quat(self, des_th, des_yaw):
        des_th = des_th[0:3]
        proj_xb_des = np.array([np.cos(des_yaw), np.sin(des_yaw), 0.0])
        if np.linalg.norm(des_th) == 0.0:
            zb_des = np.array([0,0,1])
        else:    
            zb_des = des_th / np.linalg.norm(des_th)
        yb_des = np.cross(zb_des, proj_xb_des) / np.linalg.norm(np.cross(zb_des, proj_xb_des))
        xb_des = np.cross(yb_des, zb_des) / np.linalg.norm(np.cross(yb_des, zb_des))
       
        rotmat = np.transpose(np.array([xb_des, yb_des, zb_des]))
        return rotmat

    def geo_con(self):
        des_th = self.th_des()  
        des_th = des_th[0:3]  
        r_des = self.acc2quat(des_th, 0.0)
        rot_44 = np.vstack((np.hstack((r_des,np.array([[0,0,0]]).T)), np.array([[0,0,0,1]])))
        quat_des = quaternion_from_matrix(rot_44)
       
        zb = r_des[:,2]
        thrust = self.norm_thrust_const * des_th.dot(zb)
        # print(thrust)
        
        thrust = np.maximum(0.0, np.minimum(thrust, self.max_throttle))

        now = self.get_clock().now().to_msg()
        self.att_cmd.header.stamp = now
        self.thrust_cmd.header.stamp = now
        self.att_cmd.pose.orientation.x = quat_des[0]
        self.att_cmd.pose.orientation.y = quat_des[1]
        self.att_cmd.pose.orientation.z = quat_des[2]
        self.att_cmd.pose.orientation.w = quat_des[3]
        self.thrust_cmd.thrust = thrust

    def pub_att(self):
        self.geo_con()
        self.thrust_pub.publish(self.thrust_cmd)
        self.att_pub.publish(self.att_cmd)

def main(args=None):

    rclpy.init(args=args)
    node  = OffboardControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.running = False
        node.key_thread.join()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
   main()