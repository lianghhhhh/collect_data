import rclpy
from rclpy.executors import MultiThreadedExecutor
from collect_motor_pkg.collect_data_node import CollectDataNode
from collect_motor_pkg.control_motor_node import ControlMotorNode

def main():
    rclpy.init()
    collect_data_node = CollectDataNode()
    control_motor_node = ControlMotorNode()
    executor = MultiThreadedExecutor()
    executor.add_node(collect_data_node)
    executor.add_node(control_motor_node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Keyboard interrupt, shutting down...")
    finally:
        collect_data_node.destroy_node()
        control_motor_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
