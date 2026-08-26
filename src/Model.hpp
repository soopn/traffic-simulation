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

/* MACRO VERSIONS */
#define MODEL_DESIRED_GAP(velocity, deltaVelocity)                             \
	(MIN_GAP + velocity * MIN_TIME +                                           \
	 (velocity * deltaVelocity) /                                              \
		 (2 * std::sqrt(MAX_ACCELERATION * TARGET_DECELERATION)))

#define MODEL_IDM(velocity, deltaVelocity, gap)                                \
	(MAX_ACCELERATION *                                                        \
		 (1.0 - std::pow((velocity) / TARGET_VELOCITY, MODEL_EXP)) -           \
	 MAX_ACCELERATION *                                                        \
		 std::pow(model_desired_gap((velocity), (deltaVelocity)) / (gap),      \
				  2.0))

#define IDM_ACCELERATION_LEADER(cars, vehicle)                                 \
	(MAX_ACCELERATION *                                                        \
	 (1.0 -                                                                    \
	  std::pow((cars).velocity[(vehicle)] / TARGET_VELOCITY, MODEL_EXP)))

#define IDM_ACCELERATION(cars, vehicle, leader)                                \
	(MODEL_IDM((cars).velocity[(vehicle)]),                                    \
	 (cars).velocity[(vehicle)] - (cars).velocity[(leader)],                   \
	 (cars).position[(leader)] - (cars).position[(vehicle)])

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
