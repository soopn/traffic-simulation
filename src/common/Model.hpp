#pragma once
#include "CarState.hpp"
#include <cstddef>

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

namespace Model {

/**
 * @brief get desired gap for a given car based on IDM model
 *
 * @param velocity current velocity of car
 * @param deltaVelocity difference in velocity with leading car
 * @return
 */
double model_desired_gap(double velocity, double deltaVelocity);

/**
 * @brief helper function to get the new acceleration of a car
 *
 * @param velocity current velocity of car
 * @param deltaVelocity difference in velocity with leading car
 * @param gap distance between car and leading car
 * @return new acceleration of car
 */
double model_idm(double velocity, double deltaVelocity, double gap);

/**
 * @brief returns the new acceleration of a car,
 * depends on the car ahead of it
 *
 * @param cars state of all cars in program
 * @param vehicle car index of this vehicle
 * @param leader car index of leading vehicle relative to this
 * @return returns the new acceleration of a car
 */
double idm_acceleration(const CarState& cars, int vehicle, int leader);

/**
 * @brief deems if a car finds changing lanes to be safe based on MOBIL
 *
 * @param cars state of all cars in program
 * @param vehicle index of current car
 * @param newFollower index of the potential new following car
 * @return True if model deems it safe, false otherwise
 */
bool mobil_safe(const CarState& cars, int vehicle, int newFollower);

/**
 * @brief calculate the potential gain for a given car when deciding lane
 * changes
 *
 * @param cars state of all cars
 * @param vehicle id of this vehicle
 * @param oldLeader id of the old leader car
 * @param oldFollower id olf the old follower car
 * @param newLeader id of the new leader car
 * @param newFollower id of the new follower car
 * @return potential gain when changing lanes
 */
double mobil_gain(const CarState& cars,
                  int vehicle,
                  int oldLeader,
                  int oldFollower,
                  int newLeader,
                  int newFollower);

/**
 * @brief Get the neighbours of this car
 *
 * @param lane current lane the car resides in
 * @param idx index of the car in the lane
 * @return pair of neighbours
 */
Neighbours get_neighbours(const Lane& lane, size_t idx);

Neighbours
target_neighbours(const Lane& lane, const CarState& cars, double position);

} // namespace Model
