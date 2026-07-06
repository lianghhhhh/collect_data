import os
import csv
import numpy as np
from scipy.interpolate import interp1d
import rclpy
from rclpy.node import Node
import random
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

class CollectDataNode(Node):
    def __init__(self):
        super().__init__('collect_data_node')
        self.get_logger().info("CollectDataNode 已啟動。正在記憶體中蒐集原始序列...")

        # 用於儲存時間序列資料的列表 (記憶體緩衝區)
        self.states_history = []   # 儲存結構: [相對時間, angle, velocity]
        self.commands_history = [] # 儲存結構: [相對時間, target_effort]

        # 訂閱真實馬達狀態
        self.joint_subscriber = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_callback,
            10
        )

        # 訂閱控制指令
        self.target_subscriber = self.create_subscription(
            Float64,
            '/effort_command',
            self.target_callback,
            10
        )

        # 設定儲存路徑
        home_dir = os.path.expanduser('~')
        self.filepath = os.path.join(home_dir, 'collect_data', 'motor_ou_data_fixed_20hz.csv')
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

        # 紀錄節點啟動時間基準點
        self.start_time = self.get_clock().now().nanoseconds / 1e9

    def get_relative_time(self):
        """計算自節點啟動以來的精確相對時間 (秒)"""
        return (self.get_clock().now().nanoseconds / 1e9) - self.start_time

    def joint_callback(self, msg):
        if 'Joint0' in msg.name:
            idx = msg.name.index('Joint0')
            current_time = self.get_relative_time()
            
            angle = msg.position[idx]
            velocity = msg.velocity[idx]
            
            # 僅將數據追加至記憶體，避免 Runtime I/O 阻塞
            self.states_history.append([current_time, angle, velocity])

    def target_callback(self, msg):
        current_time = self.get_relative_time()
        
        target_effort = msg.data
        
        # 僅將數據追加至記憶體
        self.commands_history.append([current_time, target_effort])

    def destroy_node(self):
        """覆寫銷毀節點函式：當節點關閉時，執行後處理與格點化對齊"""
        self.get_logger().info("接收到關閉訊號，開始進行 20Hz 後處理重採樣與存檔...")
        self.process_and_save_data()
        super().destroy_node()

    def process_and_save_data(self):
        if not self.states_history or not self.commands_history:
            self.get_logger().warn("未蒐集到足夠的數據，放棄存檔。")
            return

        # 轉換為 numpy array 進行時序矩陣運算
        states_arr = np.array(self.states_history)
        commands_arr = np.array(self.commands_history)

        t_states = states_arr[:, 0]
        y_states = states_arr[:, 1:]     # 包含 angle, velocity 的矩陣

        t_commands = commands_arr[:, 0]
        y_commands = commands_arr[:, 1]     # target_effort 向量

        # 1. 剔除因非同步或極短時間內重複接收導致的相同時間戳記
        t_states, unique_states_idx = np.unique(t_states, return_index=True)
        y_states = y_states[unique_states_idx]

        t_commands, unique_commands_idx = np.unique(t_commands, return_index=True)
        y_commands = y_commands[unique_commands_idx]

        # 2. 定義重疊的時間交集區間
        start_time = max(t_states[0], t_commands[0])
        end_time = min(t_states[-1], t_commands[-1])
        
        if start_time >= end_time:
            self.get_logger().error("指令與狀態的時間區間無重疊，無法進行對齊。")
            return

        # 3. 建立極度乾淨、等間隔的 20Hz 理想時間軸 (dt = 0.05s)
        dt = 0.05  # 20 Hz 嚴格步長
        t_ideal = np.arange(start_time, end_time, dt)

        self.get_logger().info(f"重採樣範圍: t={start_time:.2f}s 至 t={end_time:.2f}s，共 {len(t_ideal)} 筆格點資料")

        # 4. 透過線性插值 (Linear Interpolation) 將非同步序列對齊到 20Hz 網格
        # 將狀態資料對齊至理想格點
        interp_states = interp1d(t_states, y_states, axis=0, kind='linear', fill_value="extrapolate")
        y_states_aligned = interp_states(t_ideal)

        # 將控制指令對齊至理想格點
        interp_commands = interp1d(t_commands, y_commands, kind='linear', fill_value="extrapolate")
        y_commands_aligned = interp_commands(t_ideal)

        # 5. 一次性寫入 CSV 檔案
        try:
            with open(self.filepath, mode='w', newline='') as file:
                writer = csv.writer(file)
                # 寫入標頭 (可以選擇移除 time_ideal，保留它有助於驗證是否等間隔)
                header = ['target_effort', 'angle', 'velocity']
                writer.writerow(header)
                
                for i in range(len(t_ideal)):
                    writer.writerow([
                        y_commands_aligned[i],      # 插值對齊後的 target_effort
                        y_states_aligned[i, 0],     # 插值對齊後的 angle
                        y_states_aligned[i, 1],     # 插值對齊後的 velocity
                    ])
            self.get_logger().info(f"✅ 乾淨訓練資料已成功儲存至: {self.filepath}")
        except Exception as e:
            self.get_logger().error(f"CSV 檔案寫入失敗: {str(e)}")

def main(args=None):
    rclpy.init(args=args)
    node = CollectDataNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 確保在終端機按下 Ctrl+C 時，節點銷毀程序會被執行，進而觸發 process_and_save_data
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()