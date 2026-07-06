import os
import csv
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

class CollectDataNode(Node):
    def __init__(self):
        super().__init__('collect_data_node')
        self.get_logger().info("CollectDataNode has been started.")

        self.command_subscriber = self.create_subscription(
            JointState,
            'joint_command',
            self.joint_command_callback,
            10
        )
        
        self.joint_subscriber = self.create_subscription(
            JointState,
            'joint_states',
            self.joint_state_callback,
            10
        )

        self.odom_subscriber = self.create_subscription(
            Odometry,
            'odom',
            self.odom_callback,
            10
        )

        home_dir = os.path.expanduser('~')
        self.filepath = os.path.join(home_dir, 'collect_data', 'car_data_ou_turn_2.csv')
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        self.get_logger().info(f"Data will be logged to: {self.filepath}")

        with open(self.filepath, 'w') as f:
            writer = csv.writer(f)
            header = [
                'timestamp',
                'effort_command_front_left',
                'effort_command_front_right',
                'effort_command_rear_left',
                'effort_command_rear_right',
                'front_left_angle',
                'front_right_angle',
                'rear_left_angle',
                'rear_right_angle',
                'front_left_velocity',
                'front_right_velocity',
                'rear_left_velocity',
                'rear_right_velocity',
                'car_position_x',
                'car_position_y',
                'car_position_z',
                'car_orientation_x',
                'car_orientation_y',
                'car_orientation_z',
                'car_orientation_w',
                'car_linear_velocity_x',
                'car_linear_velocity_y',
                'car_linear_velocity_z',
                'car_angular_velocity_x',
                'car_angular_velocity_y',
                'car_angular_velocity_z' #add 加速度
            ]
            writer.writerow(header)

        self.timer = self.create_timer(0.05, self.log_data)

    def joint_command_callback(self, msg):
        # self.get_logger().info(f"Received joint command: {msg}")
        self.latest_joint_command = msg

    def joint_state_callback(self, msg):
        # self.get_logger().info(f"Received joint states: {msg}")
        self.latest_joint_state = msg

    def odom_callback(self, msg):
        # self.get_logger().info(f"Received odometry data: {msg}")
        self.latest_odom = msg

    def log_data(self):
        if hasattr(self, 'latest_joint_command') and hasattr(self, 'latest_joint_state') and hasattr(self, 'latest_odom'):
            names = self.latest_joint_state.name
            positions = self.latest_joint_state.position
            velocities = self.latest_joint_state.velocity
            
            # SAFE MAPPING: Find the exact index for each joint
            try:
                fl_idx = names.index('front_left_joint')
                fr_idx = names.index('front_right_joint')
                rl_idx = names.index('rear_left_joint')
                rr_idx = names.index('rear_right_joint')
                
                cmd_names = self.latest_joint_command.name
                cmd_efforts = self.latest_joint_command.effort
                cmd_fl_idx = cmd_names.index('front_left_joint')
                cmd_fr_idx = cmd_names.index('front_right_joint')
                cmd_rl_idx = cmd_names.index('rear_left_joint')
                cmd_rr_idx = cmd_names.index('rear_right_joint')
            except ValueError:
                # If a joint is missing from the message, skip saving this row to avoid crashes
                return

            with open(self.filepath, 'a') as f:
                writer = csv.writer(f)
                row = [
                    self.get_clock().now().to_msg().sec + self.get_clock().now().to_msg().nanosec * 1e-9,
                    cmd_efforts[cmd_fl_idx], cmd_efforts[cmd_fr_idx], cmd_efforts[cmd_rl_idx], cmd_efforts[cmd_rr_idx],
                    positions[fl_idx], positions[fr_idx], positions[rl_idx], positions[rr_idx],
                    velocities[fl_idx], velocities[fr_idx], velocities[rl_idx], velocities[rr_idx],
                    self.latest_odom.pose.pose.position.x, self.latest_odom.pose.pose.position.y, self.latest_odom.pose.pose.position.z,
                    self.latest_odom.pose.pose.orientation.x, self.latest_odom.pose.pose.orientation.y, self.latest_odom.pose.pose.orientation.z, self.latest_odom.pose.pose.orientation.w,
                    self.latest_odom.twist.twist.linear.x, self.latest_odom.twist.twist.linear.y, self.latest_odom.twist.twist.linear.z,
                    self.latest_odom.twist.twist.angular.x, self.latest_odom.twist.twist.angular.y, self.latest_odom.twist.twist.angular.z
                ]
                writer.writerow(row)