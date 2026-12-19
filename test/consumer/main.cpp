// Links the installed library and finds its files: prints its share directory, the model's state dimension, the first
// arm joint and link.
#include <fstream>
#include <iostream>

#include "wholebody/mpc/model.hpp"
#include "wholebody/paths.hpp"

int main()
{
  const std::string urdf = wholebody::share_dir() + "/robot/mobile_manipulator.urdf";
  if (!std::ifstream(urdf)) {
    std::cerr << "no robot description at " << urdf << "\n";
    return 1;
  }
  std::cout << "share " << wholebody::share_dir() << "\nstate dimension " << wholebody::mpc::kNx << ", first arm joint " << wholebody::mpc::kArmJoints[0]
            << ", link 0 " << wholebody::mpc::link_name(0) << "\n";
  return 0;
}
