import rclpy
from rclpy.executors import MultiThreadedExecutor
from collect_car_pkg.collect_data_node import CollectDataNode
from collect_car_pkg.control_car_node import ControlCarNode

def main():
    rclpy.init()
    collect_data_node = CollectDataNode()
    control_car_node = ControlCarNode()
    executor = MultiThreadedExecutor()
    executor.add_node(collect_data_node)
    executor.add_node(control_car_node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Keyboard interrupt, shutting down...")
    finally:
        collect_data_node.destroy_node()
        control_car_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
