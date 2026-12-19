"""The planner on mujoco-site-testbed through ROS 2: the test bed's bridge on one scenario with the arm's controllers,
the planner's node with the scenario's known map, and RViz.

    ros2 launch wholebody_motion_planner demo.launch.py [scenario:=showcase_nav] [catalog:=] [seed:=1]
        [real_time_factor:=1.0] [rviz:=true] [run_dir:=]

Give it a goal with RViz's "2D Goal Pose", or through the action navigate_to_pose. What the scenario marks as missing
from the map, and its workers, the planner learns from the lidar alone.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def read_catalog(scenario, catalog):
    """The catalog's path and content; RuntimeError for a scenario it does not have."""
    catalog = Path(catalog or get_package_share_directory("mujoco_site_testbed") + "/scenarios/catalog.yaml").absolute()
    description = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    if scenario not in description["scenarios"]:
        raise RuntimeError(f"no scenario {scenario} in {catalog}; there are " + ", ".join(description["scenarios"]))
    return catalog, description


def known_map(scenario, catalog, description, directory):
    """The planner's map parameters for a scenario: its known boxes, written by the test bed, and the site's 2D map."""
    boxes = directory / "known_map.yaml"
    export = Path(get_package_prefix("mujoco_site_testbed")) / "bin" / "testbed_export_model"
    subprocess.run([str(export), scenario, str(directory / "model.xml"), "--known-map", str(boxes),
                    "--catalog", str(catalog)], check=True)
    timeout_s = float(description["scenarios"][scenario].get("timeout_s", 120))
    parameters = {"boxes": str(boxes), "goal_timeout_s": timeout_s}
    # the site where the test bed finds it: beside a catalog in a directory `scenarios`, else its own. Its 2D map, when
    # it has one, shows its boxes, the first ones of the file
    site = catalog.parent.parent / "sites" / description["site"]
    if catalog.parent.name != "scenarios" or not site.is_dir():
        site = Path(get_package_share_directory("mujoco_site_testbed")) / "sites" / description["site"]
    if (site / "map.yaml").exists():
        parameters["route_map"] = str(site / "map.yaml")
        site_boxes = yaml.safe_load((site / "boxes.yaml").read_text(encoding="utf-8"))["boxes"]
        parameters["route_map_boxes"] = len(site_boxes)
    return parameters


def start(context):
    argument = {name: LaunchConfiguration(name).perform(context)
                for name in ("scenario", "catalog", "seed", "real_time_factor", "run_dir")}
    catalog, description = read_catalog(argument["scenario"], argument["catalog"])
    directory = Path(tempfile.mkdtemp(prefix="wholebody_demo_"))
    try:
        parameters = known_map(argument["scenario"], catalog, description, directory)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    testbed = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("mujoco_site_testbed")) / "launch" / "testbed.launch.py")),
        launch_arguments={**argument, "arm_control": "true", "rviz": "false"}.items())
    planner = Node(package="wholebody_motion_planner", executable="planner_node", name="wholebody_planner",
                   output="screen", parameters=[{"use_sim_time": True, "stall_s": 45.0, **parameters}])
    clean_up = RegisterEventHandler(OnShutdown(
        on_shutdown=lambda event, context: shutil.rmtree(directory, ignore_errors=True)))
    return [testbed, planner, clean_up]


def generate_launch_description():
    share = Path(get_package_share_directory("wholebody_motion_planner"))
    # RViz outside the function above: the test bed's launch file sets `rviz` for what follows it
    rviz = Node(package="rviz2", executable="rviz2", arguments=["-d", str(share / "rviz" / "demo.rviz")],
                parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz")))
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="showcase_nav", description="a scenario of the catalog"),
        DeclareLaunchArgument("catalog", default_value="", description="a catalog file (empty: the test bed's)"),
        DeclareLaunchArgument("seed", default_value="1", description="the lidar noise seed"),
        DeclareLaunchArgument("real_time_factor", default_value="1.0", description="lower it on a slow computer"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("run_dir", default_value="", description="where plant_truth.json goes (empty: none)"),
        rviz,
        OpaqueFunction(function=start),
    ])
