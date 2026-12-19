"""The demo end to end: launches it without RViz, sends the scenario's goals one after the other through the action, and
checks that every one is reached and that the test bed saw no contact.

    test_demo.py SCENARIO [--real-time-factor F] [--startup-s S]     # in a sourced workspace

Prints one JSON object: the goals with their times, the planner's last diagnostics, and the ground truth.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions


def wait(node, future, timeout_s, alive):
    """The future's result, or None after `timeout_s` of wall time or once `alive` says no."""
    end = time.monotonic() + timeout_s
    while not future.done() and time.monotonic() < end and alive():
        rclpy.spin_until_future_complete(node, future, timeout_sec=1.0)
    return future.result() if future.done() else None


def drive(node, client, target, timeout_s, alive):
    """One goal: how it ended, with its time on the simulation's clock."""
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = float(target[0]), float(target[1])
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(target[2] / 2), math.cos(target[2] / 2)
    handle = wait(node, client.send_goal_async(goal), 30.0, alive)
    if handle is None or not handle.accepted:
        return {"goal": target, "end": "refused"}
    began = node.get_clock().now()
    done = wait(node, handle.get_result_async(), timeout_s, alive)
    if done is None:
        return {"goal": target, "end": "no result"}
    reached = done.status == GoalStatus.STATUS_SUCCEEDED
    end = "reached" if reached else done.result.error_msg or f"status {done.status}"
    return {"goal": target, "end": end, "time_s": round((node.get_clock().now() - began).nanoseconds * 1e-9, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scenario")
    parser.add_argument("--real-time-factor", type=float, default=1.0)
    parser.add_argument("--startup-s", type=float, default=90.0, help="how long the demo may take to come up")
    args = parser.parse_args()
    try:
        get_package_share_directory("wholebody_motion_planner")
        catalog = Path(get_package_share_directory("mujoco_site_testbed")) / "scenarios" / "catalog.yaml"
    except PackageNotFoundError as error:
        print(f"test_demo: skipped, no package {error} in the sourced workspaces", file=sys.stderr)
        return 77
    scenario = yaml.safe_load(catalog.read_text(encoding="utf-8"))["scenarios"][args.scenario]
    report = {"scenario": args.scenario, "real_time_factor": args.real_time_factor, "goals": []}

    with tempfile.TemporaryDirectory() as directory:
        log = open(Path(directory) / "launch.log", "w+", encoding="utf-8")
        launch = subprocess.Popen(
            ["ros2", "launch", "wholebody_motion_planner", "demo.launch.py", f"scenario:={args.scenario}", "rviz:=false",
             f"real_time_factor:={args.real_time_factor}", f"run_dir:={directory}"],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        # interrupted or terminated, this script still stops the launch: Python gets the signals, not ROS
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("test_demo", parameter_overrides=[Parameter("use_sim_time", value=True)])
        diagnostics = {}
        heard = [0.0]  # when the planner last reported (wall time); it does every second of the simulation

        def keep(message):
            heard[0] = time.monotonic()
            for status in message.status:
                if status.name.startswith("wholebody_planner"):
                    diagnostics.update({value.key: int(value.value) for value in status.values})

        node.create_subscription(DiagnosticArray, "/diagnostics", keep, 10)
        def alive():
            return launch.poll() is None and time.monotonic() - heard[0] < 10.0 + 5.0 / args.real_time_factor

        client = ActionClient(node, NavigateToPose, "navigate_to_pose")
        try:
            # the planner reports once it runs: the bridge, the arm's controller and the lidar are there
            end = time.monotonic() + args.startup_s
            while not diagnostics and time.monotonic() < end and launch.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.2)
            if diagnostics and client.wait_for_server(timeout_sec=10.0):
                for target in scenario["goals"]:
                    timeout_s = 30.0 + 1.5 * scenario.get("timeout_s", 120) / args.real_time_factor
                    report["goals"].append(drive(node, client, target, timeout_s, alive))
                    if report["goals"][-1]["end"] != "reached":
                        break
                # the last second's diagnostics
                end = time.monotonic() + 1.2 / args.real_time_factor
                while time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=0.1)
        finally:
            # as Ctrl-C: the launch file's own nodes get the signal from it, and the bridge writes its ground truth
            if launch.poll() is None:
                launch.send_signal(signal.SIGINT)
            try:
                launch.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGKILL)
            node.destroy_node()
            rclpy.try_shutdown()
        report["diagnostics"] = diagnostics
        truth = Path(directory) / "plant_truth.json"
        report["truth"] = json.loads(truth.read_text(encoding="utf-8")) if truth.exists() else None
        reached = [g["end"] for g in report["goals"]] == ["reached"] * len(scenario["goals"])
        contacts = report["truth"]["plant_contacts"] if report["truth"] else None
        seen = diagnostics.get("scans", 0) > 0  # with the lidar's perception running
        ok = reached and contacts == 0 and seen
        print(json.dumps(report))
        if not ok:
            log.seek(0)
            print("".join(log.readlines()[-60:]), file=sys.stderr)
            print(f"test_demo: FAILED: goals reached {reached}, contacts {contacts}, scans seen {seen}", file=sys.stderr)
        log.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
