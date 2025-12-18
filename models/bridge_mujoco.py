#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

import mujoco
from mujoco import viewer
import numpy as np
from pathlib import Path


# =========================
# 你要控制/发布的关节列表
# 机械臂 7 个 + 手指 2 个
# =========================
ARM_JOINTS = [
    "panda_joint1", "panda_joint2", "panda_joint3",
    "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"
]

# 常见的 Panda 手指 joint 名（如果你的 xml 不是这个，会在日志里提示）
HAND_JOINTS_CANDIDATES = [
    ("panda_finger_joint1", "panda_finger_joint2"),
    ("panda_finger_joint", "panda_finger_joint"),  # 有的模型会用 mimic/同名（不常见）
]


class MjBridge(Node):
    def __init__(self, xml_path: str):
        super().__init__("mj_bridge")

        # 1) 加载 MuJoCo 模型
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.get_logger().info(f"MuJoCo model loaded from: {xml_path}")

        # 打印一下模型里所有 joint 名（排错非常有用）
        all_joints = [self.model.joint(i).name for i in range(self.model.njnt)]
        self.get_logger().info(f"MuJoCo joints ({len(all_joints)}): {all_joints}")

        # 2) 打开 MuJoCo viewer（被动模式：我们自己控制步进）
        self.viewer = viewer.launch_passive(self.model, self.data)
        self.get_logger().info("MuJoCo viewer started (passive).")

        # 3) 找到手指关节（兼容不同 XML 命名）
        self.hand_joints = self._detect_hand_joints(all_joints)
        if self.hand_joints:
            self.get_logger().info(f"Detected hand joints: {self.hand_joints}")
        else:
            self.get_logger().warn(
                "No hand joints detected in MuJoCo model! "
                "Gripper will NOT move until you fix HAND joint names."
            )

        # 4) 最终我们要控制/发布的关节：arm + hand（如果 hand 找不到就只控制 arm）
        self.joints = ARM_JOINTS + (list(self.hand_joints) if self.hand_joints else [])

        # 5) 关节在 qpos/qvel 里的索引
        #    注意：如果你的 XML 里没有对应 joint 名，这里会报错，所以我们提前检测 hand
        self.qpos_id = [self.model.joint(name).qposadr[0] for name in self.joints]

        # 6) 订阅 MoveIt/ros2_control 发送的轨迹（arm + hand）
        #    你之前只订阅 arm，夹爪不动的根因就在这里
        self.sub_traj_arm = self.create_subscription(
            JointTrajectory,
            "/panda_arm_controller/joint_trajectory",
            self.on_traj,
            10
        )

        self.sub_traj_hand = self.create_subscription(
            JointTrajectory,
            "/panda_hand_controller/joint_trajectory",
            self.on_traj,
            10
        )

        # 7) 发布 /joint_states 给 RViz/MoveIt（必须包含你要显示的 joint）
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)

        # 8) 控制周期：200 Hz
        self.timer = self.create_timer(0.005, self.loop)

        # 9) PD 控制参数（可以后续调）
        #    你用的是 torque 控制：tau = kp*(q_target-q) - kd*dq
        self.target = np.zeros(len(self.joints), dtype=np.float64)
        self.kp = 120.0
        self.kd = 2.0

        self.get_logger().info(
            f"MjBridge initialized. Controlling joints: {self.joints}. "
            "Waiting for trajectories..."
        )

    # =========================
    # 自动检测手指关节
    # =========================
    def _detect_hand_joints(self, all_joints):
        # 返回 tuple(str,str) 或 None
        for j1, j2 in HAND_JOINTS_CANDIDATES:
            if (j1 in all_joints) and (j2 in all_joints):
                return (j1, j2)
        return None

    # =========================
    # 回调：收到轨迹
    # 关键点：轨迹消息里可能只包含 arm 或只包含 hand
    # 所以我们要“只更新出现的关节”，不要假设全都有
    # =========================
    def on_traj(self, msg: JointTrajectory):
        if not msg.points:
            return

        last = msg.points[-1]
        name_to_idx = {n: i for i, n in enumerate(msg.joint_names)}

        updated = []
        for local_i, joint_name in enumerate(self.joints):
            if joint_name in name_to_idx:
                src_i = name_to_idx[joint_name]
                # 防御：有的轨迹 points 里 positions 可能比 joint_names 短（很少见但防一下）
                if src_i < len(last.positions):
                    self.target[local_i] = last.positions[src_i]
                    updated.append(joint_name)

        if updated:
            self.get_logger().info(
                f"New target updated joints: {updated} | target={self.target.round(3)}"
            )

    # =========================
    # 主循环：控制 + 仿真步进 + viewer sync + joint_states 发布
    # =========================
    def loop(self):
        # viewer 被关就退出
        if self.viewer is None or not self.viewer.is_running():
            self.get_logger().warn("MuJoCo viewer closed, shutting down node...")
            rclpy.shutdown()
            return

        # 1) 当前关节角/速度
        q = self.data.qpos[self.qpos_id]
        dq = self.data.qvel[self.qpos_id]

        # 2) PD 力矩控制
        tau = self.kp * (self.target - q) - self.kd * dq

        # 3) 写入 ctrl
        #    注意：MuJoCo 的 ctrl 维度取决于你的 actuator 数量
        #    这里按最小长度写入，避免越界
        n = min(len(self.data.ctrl), len(tau))
        self.data.ctrl[:n] = tau[:n]

        # 4) 仿真前进一步
        mujoco.mj_step(self.model, self.data)

        # 5) 同步 viewer
        self.viewer.sync()

        # 6) 发布 /joint_states（供 RViz/MoveIt 看到实时姿态）
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.joints
        js.position = self.data.qpos[self.qpos_id].tolist()
        js.velocity = self.data.qvel[self.qpos_id].tolist()
        self.pub_js.publish(js)


def main():
    rclpy.init()

    # 默认加载与脚本同目录的 panda_minimal.xml
    xml_path = str(Path(__file__).with_name("panda_minimal.xml"))

    node = MjBridge(xml_path=xml_path)
    try:
        rclpy.spin(node)
    finally:
        # 这里 viewer 会随进程退出，不需要手动关
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()