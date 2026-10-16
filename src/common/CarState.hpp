#pragma once
#include <cstdint>
#include <cstdlib>
#include <vector>

struct CarState
{
    double* position;
    double* velocity;
    double* acceleration;

    uint8_t* lane;

    // BUG: segfaults when called but only with nvcc?
    ~CarState()
    {
        std::free((double*)this->position);
        std::free((double*)this->velocity);
        std::free((double*)this->acceleration);
        std::free((double*)this->lane);
    }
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
