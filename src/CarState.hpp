#pragma once
#include <cstdint>
#include <vector>

struct CarState
{
	std::vector<double> position;
	std::vector<double> velocity;
	std::vector<double> acceleration;

	std::vector<uint8_t> lane;
};

struct Lane
{
	std::vector<int> vehicles;
};

struct LaneChange
{
	int vehicle;
	int from;
	int to;
};

struct Neighbours
{
	int leader;
	int follower;
};
