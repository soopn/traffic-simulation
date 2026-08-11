#include <vector>
struct CarState
{
	std::vector<double> position;
	std::vector<double> velocity;
	std::vector<double> acceleration;

	// std::vector<uint64_t> lane;
};
