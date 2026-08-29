#pragma once
#include "CarState.hpp"

const double MAX_ACCELERATION = 5.0f;
const double TARGET_DECELERATION = 1.5f;
const double TARGET_VELOCITY = 50.f;
const double MIN_GAP = 5.f;
const double MIN_TIME = 1.f;
const double MODEL_EXP = 3.f;
const double POLITENESS = 0.5;
const double SAFE_BRAKING = 4.0;

// TODO: compare with inline
namespace Model {

double model_desired_gap(double velocity, double deltaVelocity);

double model_idm(double velocity, double deltaVelocity, double gap);

double idm_acceleration_leader(const CarState& cars, int vehicle);

double idm_acceleration(const CarState& cars, int vehicle, int leader);

bool mobil_safe(const CarState& cars, int vehicle, int newFollower);

double mobil_gain(const CarState& cars,
				  int vehicle,
				  int oldLeader,
				  int oldFollower,
				  int newLeader,
				  int newFollower);

Neighbours get_neighbours(const Lane& lane, size_t idx);

Neighbours
target_neighbours(const Lane& lane, const CarState& cars, double position);

} // namespace Model
