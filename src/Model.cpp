#include "Model.hpp"
#include <cmath>

/* MACRO VERSIONS */

#define IDM_ACCELERATION_LEADER(cars, vehicle)                                 \
	(MAX_ACCELERATION *                                                        \
	 (1.0 -                                                                    \
	  std::pow((cars).velocity[(vehicle)] / TARGET_VELOCITY, MODEL_EXP)))

double Model::model_desired_gap(double velocity, double deltaVelocity)
{
	return MIN_GAP + velocity * MIN_TIME +
		   (velocity * deltaVelocity) /
			   (2 * std::sqrt(MAX_ACCELERATION * TARGET_DECELERATION));
}

double Model::model_idm(double velocity, double deltaVelocity, double gap)
{
	double desiredGap = Model::model_desired_gap(velocity, deltaVelocity);

	double vFree =
		MAX_ACCELERATION * (1 - pow(velocity / TARGET_VELOCITY, MODEL_EXP));
	double vInteraction = -MAX_ACCELERATION * pow(desiredGap / gap, 2.f);
	double result = vFree + vInteraction;

	return result;
}

double Model::idm_acceleration_leader(const CarState& cars, int vehicle)
{
	return MAX_ACCELERATION *
		   (1.0 -
			std::pow(cars.velocity[vehicle] / TARGET_VELOCITY, MODEL_EXP));
}

// TODO: try macro?
double Model::idm_acceleration(const CarState& cars, int vehicle, int leader)
{
	if (leader == -1) {
		return MAX_ACCELERATION *
			   (1.0 -
				std::pow(cars.velocity[vehicle] / TARGET_VELOCITY, MODEL_EXP));
	}

	double gap = cars.position[leader] - cars.position[vehicle];
	double dv = cars.velocity[vehicle] - cars.velocity[leader];

	return Model::model_idm(cars.velocity[vehicle], dv, gap);
}

// TODO: try macro?
Neighbours Model::get_neighbours(const Lane& lane, size_t idx)
{
	Neighbours n;
	n.follower = (idx == 0) ? -1 : lane.vehicles[idx - 1];
	n.leader = (idx + 1 >= lane.vehicles.size()) ? -1 : lane.vehicles[idx + 1];

	return n;
}

// TODO: maybe keep it sorted with data struct?
Neighbours Model::target_neighbours(const Lane& lane,
									const CarState& cars,
									double position)
{
	Neighbours n{-1, -1};

	for (size_t i = 0; i < lane.vehicles.size(); i++) {
		int v = lane.vehicles[i];

		if (cars.position[v] > position) {
			n.leader = v;

			if (i > 0)
				n.follower = lane.vehicles[i - 1];

			return n;
		}
	}

	if (!lane.vehicles.empty())
		n.follower = lane.vehicles.back();

	return n;
}

// TODO: make macro
bool Model::mobil_safe(const CarState& cars, int vehicle, int newFollower)
{
	if (newFollower == -1)
		return true;

	double gap = cars.position[vehicle] - cars.position[newFollower];
	double dv = cars.velocity[newFollower] - cars.velocity[vehicle];
	double a = model_idm(cars.velocity[newFollower], dv, gap);

	return a > -SAFE_BRAKING;
}

double Model::mobil_gain(const CarState& cars,
						 int vehicle,
						 int oldLeader,
						 int oldFollower,
						 int newLeader,
						 int newFollower)
{
	double a_old = idm_acceleration(cars, vehicle, oldLeader);
	double a_new = idm_acceleration(cars, vehicle, newLeader);

	double self_gain = a_new - a_old;
	double follower_effect = 0.0;

	if (newFollower != -1) {
		double before = idm_acceleration(cars, newFollower, newLeader);

		double after =
			model_idm(cars.velocity[newFollower],
					  cars.velocity[newFollower] - cars.velocity[vehicle],
					  cars.position[vehicle] - cars.position[newFollower]);

		follower_effect += after - before;
	}

	if (oldFollower != -1) {
		double before = idm_acceleration(cars, oldFollower, vehicle);
		double after = idm_acceleration(cars, oldFollower, oldLeader);

		follower_effect += after - before;
	}

	return self_gain + POLITENESS * follower_effect;
}
