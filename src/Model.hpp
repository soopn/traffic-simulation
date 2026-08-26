#pragma once
#include "CarState.hpp"

namespace Model {

// #define model_desired_gap(velocity, deltaVelocity) \
// 	(MIN_GAP + velocity * MIN_TIME +                                           \
// 	 (velocity * deltaVelocity) /                                              \
// 		 (2 * std::sqrt(MAX_ACCELERATION * TARGET_DECELERATION)))
double model_desired_gap(double velocity, double deltaVelocity);

// #define model_idm(velocity, deltaVelocity, gap) \
// 	MAX_ACCELERATION * (1 - pow(velocity / TARGET_VELOCITY, MODEL_EXP)) +      \
// 		-MAX_ACCELERATION* pow(desiredGap / gap, 2.f)
double model_idm(double velocity, double deltaVelocity, double gap);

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
