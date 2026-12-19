#include "wholebody/known_map.hpp"

#include <stdexcept>

#include <Eigen/Geometry>

#include <yaml-cpp/yaml.h>

namespace wholebody
{
bool tilted(const Box & box) {return box.roll != 0.0 || box.pitch != 0.0;}

Eigen::Matrix3d rotation(const Box & box)
{
  const Eigen::AngleAxisd yaw(box.yaw, Eigen::Vector3d::UnitZ());
  if (!tilted(box)) return yaw.toRotationMatrix();
  return (yaw * Eigen::AngleAxisd(box.pitch, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(box.roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
}

Eigen::Vector3d half_extent(const Box & box) {return rotation(box).cwiseAbs() * box.size / 2.0;}

std::vector<Box> load_boxes(const std::string & yaml_path)
{
  const auto root = YAML::LoadFile(yaml_path);
  if (root["frame_id"].as<std::string>() != "map") throw std::invalid_argument("planning boxes must be in map");
  std::vector<Box> boxes;
  for (const auto & box : root["boxes"]) {
    const auto c = box["center"], s = box["size"];
    boxes.push_back({box["name"].as<std::string>(),
                     {c[0].as<double>(), c[1].as<double>(), c[2].as<double>()},
                     {s[0].as<double>(), s[1].as<double>(), s[2].as<double>()},
                     box["yaw"] ? box["yaw"].as<double>() : 0.0,
                     box["roll"] ? box["roll"].as<double>() : 0.0,
                     box["pitch"] ? box["pitch"].as<double>() : 0.0});
  }
  return boxes;
}

}  // namespace wholebody
