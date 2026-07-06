import math
import random
from rclpy.node import Node
from scipy.signal import chirp
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

class ControlMotorNode(Node):
    def __init__(self):
        super().__init__('control_motor_node')
        self.get_logger().info("ControlMotorNode has been started.")

        self.effort_pub = self.create_publisher(Float64, '/effort_command', 10)

        # self.joint_subscriber = self.create_subscription(
        #     JointState,
        #     '/joint_states',
        #     self.joint_callback,
        #     10
        # )

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # self.current_effort = 5.0
        # self.is_forward = True
        # self.command_expires_at = self.get_clock().now().nanoseconds + int(random.uniform(2.0, 6.0) * 1e9)

        # 狀態變數
        self.current_effort = 0.0       # 當前實際送出的指令
        self.target_ou_effort = 0.0     # OU Process 產生的理想目標
        self.ou_state = 0.0

        self.hr_phase = 'HOLD'
        self.hr_timer = 0.0
        self.hr_current_val = 0.0
        self.hr_target_val = 0.0
        self.hr_hold_time = 4.0
        self.hr_ramp_time = 2.0

        self.chirp_cycle_duration = 60.0

        # 控制頻率 (Hz) 與時間間隔 (dt)
        self.hz = 20.0
        self.dt = 1.0 / self.hz
        self.timer = self.create_timer(self.dt, self.control_callback)

    # def joint_callback(self, msg):
    #     if 'RevoluteJoint' in msg.name:
    #         # Find the index of our specific joint in the array
    #         idx = msg.name.index('RevoluteJoint')
    #         self.angle = msg.position[idx]
    #         self.velocity = msg.velocity[idx]
    #         self.effort = msg.effort[idx]

    def control_callback(self):
        now = self.get_clock().now().nanoseconds
        current_time = now / 1e9
        elapsed_time = current_time - self.start_time
        current_mode = 'HOLD_RAMP'  # Change this to 'CHIRP', 'OU_PROCESS', 'HOLD_RAMP', 

        if current_mode == 'CHIRP':
            # 讓 Chirp 訊號在設定的週期內重複掃頻 (例如每 60 秒從低頻掃到高頻一次)
            chirp_t = elapsed_time % self.chirp_cycle_duration
            target_effort = self.scenario_chirp_signal(chirp_t)
            max_rate_per_sec = 250.0
        elif current_mode == 'OU_PROCESS':
            # 預設與其他輸入皆視為 HUMAN_OU
            target_effort = self.scenario_ou_process(self.dt)
            max_rate_per_sec = 15.0 
        elif current_mode == 'HOLD_RAMP':
            target_effort = self.scenario_hold_and_ramp(self.dt)
            max_rate_per_sec = 250.0

        self.current_effort = self.apply_rate_limiter(
            target=target_effort, 
            current=self.current_effort, 
            max_rate=max_rate_per_sec, 
            dt=self.dt
        )

        effort_msg = Float64()
        effort_msg.data = self.current_effort
        self.effort_pub.publish(effort_msg)


    # ---------------------------------------------------------
    # SCENARIO 1: Random Stepped Effort (Your Original Logic)
    # Best for: Basic step-response and baseline training.
    # ---------------------------------------------------------
    def scenario_random_steps(self, now):
        if now >= self.command_expires_at:
            if self.is_forward:
                self.current_effort = min(self.current_effort + 5.0, 20.0)
            else:
                self.current_effort = max(self.current_effort - 5.0, -20.0)

            if random.random() < 0.3:
                self.is_forward = not self.is_forward

            self.command_expires_at = now + int(random.uniform(2.0, 6.0) * 1e9)
            self.get_logger().info(f"Random Step: {self.current_effort:.2f}")
            
        return self.current_effort

    # ---------------------------------------------------------
    # SCENARIO 2: Ornstein-Uhlenbeck (OU) Process TODO: 維持久一點的隨機性且平滑的變化
    # Best for: Emulating a human operator smoothly moving a joystick.
    # ---------------------------------------------------------
    def scenario_ou_process(self, dt):
        """
        調整過的 OU Process：
        較小的 theta (拉回均值的力量較弱，讓隨機性維持更久)
        較小的 sigma (減少高頻神經質抖動)
        """
        theta = 0.5   
        mu = 0.0      
        sigma = 1.2   
        
        noise = sigma * random.gauss(0, 1) * math.sqrt(dt)
        self.ou_state += theta * (mu - self.ou_state) * dt + noise
        
        # 放大訊號並限制在物理極限內 (-20 到 20)
        effort = max(min(self.ou_state * 8.0, 20.0), -20.0)
        return effort

    # ---------------------------------------------------------
    # SCENARIO 3: Chirp Signal (Frequency Sweep)
    # Best for: Finding the physical inertia limits of the motor.
    # ---------------------------------------------------------
    def scenario_chirp_signal(self, t, amplitude=18.0, f0=0.05, f1=1.8):
        """
        利用 scipy.signal.chirp 產生平滑且符合物理連續性的掃頻訊號
        t: 系統經過的時間 (秒)
        f0: t=0 時的初始頻率 (Hz)
        t1: 目標時間點 (秒)
        f1: 在 t1 時刻達到的頻率 (Hz)
        """
        # method='linear' 代表頻率隨時間成線性增長
        # 強制轉型為 float，避免 numpy.float64 在 ROS2 publish 時發生型別錯誤
        effort = float(amplitude * chirp(t, f0=f0, t1=self.chirp_cycle_duration, f1=f1, method='linear'))
        return effort

    # ---------------------------------------------------------
    # SCENARIO 4: Hard Reversals (Multi-Step Sequence)
    # Best for: Capturing high-acceleration limits and abrupt stops.
    # ---------------------------------------------------------
    def scenario_hard_reversals(self, now):
        if now >= self.command_expires_at:
            # Cycle to the next hard-coded step in the sequence
            self.step_index = (self.step_index + 1) % len(self.step_sequence)
            self.current_effort = self.step_sequence[self.step_index]
            
            # Hold each extreme state for exactly 2 seconds
            self.command_expires_at = now + int(2.0 * 1e9)
            self.get_logger().info(f"Hard Reversal: {self.current_effort:.2f}")
            
        return self.current_effort
    
    # ---------------------------------------------------------
    # SCENARIO 5: Hold and Ramp (Smooth Transition Between Steps)
    # Best for: Testing the system's response to gradual changes and maintaining stability.
    # ---------------------------------------------------------
    def scenario_hold_and_ramp(self, dt):
        """
        動態隨機狀態機：每次維持與漸變的時間、目標值都是隨機的。
        完全杜絕模型背誦序列，並涵蓋所有的馬達物理操作空間。
        """
        self.hr_timer += dt
        
        if self.hr_phase == 'HOLD':
            if self.hr_timer >= self.hr_hold_time:
                # 維持時間結束，切換到漸變階段
                self.hr_phase = 'RAMP'
                self.hr_timer = 0.0
                
                # 隨機決定下一個目標值 (例如 -20 到 20 之間)
                self.hr_target_val = random.uniform(-20.0, 20.0)
                
                # 隨機決定這次漸變要花多長時間 (2.0 秒到 5.0 秒之間)
                self.hr_ramp_time = random.uniform(2.0, 5.0)
                
            return self.hr_current_val
            
        elif self.hr_phase == 'RAMP':
            if self.hr_timer >= self.hr_ramp_time:
                # 漸變時間結束，切換到維持階段
                self.hr_phase = 'HOLD'
                self.hr_timer = 0.0
                
                # 將當前值更新為目標值
                self.hr_current_val = self.hr_target_val
                
                # 隨機決定這次要維持多長時間 (1.0 秒到 5.0 秒之間)
                self.hr_hold_time = random.uniform(1.0, 5.0)
                
                return self.hr_current_val
            
            # 在漸變過程中，計算線性插值 (Lerp)
            alpha = self.hr_timer / self.hr_ramp_time
            effort = self.hr_current_val + alpha * (self.hr_target_val - self.hr_current_val)
            return effort
    

    def apply_rate_limiter(self, target, current, max_rate, dt):
        """
        限制訊號變化的斜率，避免瞬間的 Step Change
        """
        max_delta = max_rate * dt
        delta = target - current
        
        if delta > max_delta:
            return current + max_delta
        elif delta < -max_delta:
            return current - max_delta
        else:
            return target