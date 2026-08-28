#include <iostream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <CsvWriter.hpp>
#include <CarState.hpp>
#include <Common.hpp>

struct Arguments
{
	uint64_t numLanes;
	int numCars;
	uint64_t maxTime;
};

const char* OUT_FILE = "output.csv";
const uint64_t END_TIME = 1000;

// #define MERGESORT_IMPLEMENTATION
// #define WRITE_TO_CSV

const int NUM_CARS = 300;
const int NUM_LANES = 4;
const double MAX_ACCELERATION = 5.0f;
const double TARGET_DECELERATION = 1.5f;
const double TARGET_VELOCITY = 50.f;
const double MIN_GAP = 5.f;
const double MIN_TIME = 1.f;
const double MODEL_EXP = 3.f;
const double POLITENESS = 0.5;
const double LANE_CHANGE_THRESHOLD = 0.2;
const double SAFE_BRAKING = 4.0;

double timestamp = 0.0;
const double dt = 0.1;

CarState init_cars(const Arguments& args);
double model_desired_gap(double velocity, double deltaVelocity);
double model_idm(double velocity, double deltaVelocity, double gap);
double idm_acceleration(const CarState& cars, int vehicle, int leader);
Neighbours get_neighbours(const Lane& lane, size_t idx);
Neighbours
target_neighbours(const Lane& lane, const CarState& cars, double position);
bool mobil_safe(const CarState& cars, int vehicle, int newFollower);
double mobil_gain(const CarState& cars,
				  int vehicle,
				  int oldLeader,
				  int oldFollower,
				  int newLeader,
				  int newFollower);
void write_car_data(CsvWriter& csv,
					uint64_t timestamp,
					const std::vector<Lane>& lanes,
					const std::vector<double>& positions,
					const std::vector<double>& velocities,
					const std::vector<double>& accelerations);
void sort_lanes(std::vector<Lane>& lanes, const CarState& cars);
void apply_lane_changes(const LaneChange& change,
						std::vector<Lane>& lanes,
						CarState& cars);
void update_car_state(const Arguments& args, CarState& cars, std::vector<Lane>& lanes);
void main_loop(const Arguments& args, CarState& cars,
			   std::vector<Lane>& lanes,
			   std::vector<LaneChange>& laneChanges,
			   CsvWriter& csv);
Arguments parse_args(int argc, char* argv[])
{
	Arguments args;
	if (argc == 1) {
		args = {
			.numLanes = NUM_LANES, .numCars = NUM_CARS, .maxTime = END_TIME};

	} else if (argc == 4) {
		args = {.numLanes = std::stoull(argv[1]),
				.numCars = std::stoi(argv[2]),
				.maxTime = std::stoull(argv[3])};

	} else
		exit(-1);

	return args;
}


int main(int argc, char* argv[])
{
	const Arguments args = parse_args(argc, argv);

	// For logging and visualising
	CsvWriter csv = CsvWriter(OUT_FILE);

	CarState cars = init_cars(args);
	std::vector<LaneChange> laneChanges;

    std::vector<Lane> lanes;
    lanes.reserve(args.numLanes);
    
    for (int i = 0; i < args.numLanes; ++i)
    lanes.emplace_back();

	// place all cars in lane 0
	for (int i = 0; i < args.numCars; i++) {
		lanes[0].vehicles.push_back(i);
		cars.lane.push_back(0);
	}

	// clang-format off
    #ifdef WRITE_TO_CSV
	write_car_data(
		csv, timestamp, lanes, cars.position, cars.velocity, cars.acceleration);
    #endif // WRITE_TO_CSV
	// clang-format on

	auto start = std::chrono::high_resolution_clock::now();
	while (timestamp < args.maxTime) {
		main_loop(args, cars, lanes, laneChanges, csv);

		// clang-format off
        #ifdef WRITE_TO_CSV
		write_car_data(csv,
					   timestamp,
					   lanes,
					   cars.position,
					   cars.velocity,
					   cars.acceleration);
        #endif // WRITE_TO_CSV
		// clang-format on
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> duration = end - start;

	std::cout << "Runtime Loop Duration: " << duration.count() << " seconds"
			  << std::endl;
	return 0;
	;
}

CarState init_cars(const Arguments& args)
{
	CarState cars;

	cars.position.resize(args.numCars);
	cars.velocity.resize(args.numCars);
	cars.acceleration.resize(args.numCars);
	cars.lane.resize(args.numCars);

	for (int i = 0; i < args.numCars; ++i) {
		cars.position[i] = 100.0 * i;
		cars.velocity[i] = 20.0;
		cars.acceleration[i] = 0.0;
		cars.lane[i] = 0;
	}

	cars.velocity[args.numCars - 1] = 10.0;

	return cars;
}

void write_car_data(CsvWriter& csv,
					uint64_t timestamp,
					const std::vector<Lane>& lanes,
					const std::vector<double>& positions,
					const std::vector<double>& velocities,
					const std::vector<double>& accelerations)
{
	for (int laneId = 0; laneId < NUM_LANES; ++laneId) {
		const Lane& lane = lanes[laneId];

		for (size_t i = 0; i < lane.vehicles.size(); ++i) {
			int vehicle = lane.vehicles[i];

			csv.wl(timestamp,
				   laneId,
				   vehicle,
				   velocities[vehicle],
				   positions[vehicle]);
		}
	}
}

// TODO: make macro
double model_desired_gap(double velocity, double deltaVelocity)
{
	return MIN_GAP + velocity * MIN_TIME +
		   (velocity * deltaVelocity) /
			   (2 * std::sqrt(MAX_ACCELERATION * TARGET_DECELERATION));
}

// TODO: make macro
double model_idm(double velocity, double deltaVelocity, double gap)
{
	double desiredGap = model_desired_gap(velocity, deltaVelocity);

	double vFree =
		MAX_ACCELERATION * (1 - pow(velocity / TARGET_VELOCITY, MODEL_EXP));
	double vInteraction = -MAX_ACCELERATION * pow(desiredGap / gap, 2.f);
	double result = vFree + vInteraction;

	return result;
}

// TODO: try macro
double idm_acceleration(const CarState& cars, int vehicle, int leader)
{
	if (leader == -1) {
		return MAX_ACCELERATION *
			   (1.0 -
				std::pow(cars.velocity[vehicle] / TARGET_VELOCITY, MODEL_EXP));
	}

	double gap = cars.position[leader] - cars.position[vehicle];
	double dv = cars.velocity[vehicle] - cars.velocity[leader];

	return model_idm(cars.velocity[vehicle], dv, gap);
}

Neighbours get_neighbours(const Lane& lane, size_t idx)
{
	Neighbours n;
	n.follower = (idx == 0) ? -1 : lane.vehicles[idx - 1];
	n.leader = (idx + 1 >= lane.vehicles.size()) ? -1 : lane.vehicles[idx + 1];

	return n;
}

Neighbours
target_neighbours(const Lane& lane, const CarState& cars, double position)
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

bool mobil_safe(const CarState& cars, int vehicle, int newFollower)
{
	if (newFollower == -1)
		return true;

	double gap = cars.position[vehicle] - cars.position[newFollower];
	double dv = cars.velocity[newFollower] - cars.velocity[vehicle];
	double a = model_idm(cars.velocity[newFollower], dv, gap);

	return a > -SAFE_BRAKING;
}

double mobil_gain(const CarState& cars,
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

void sort_lanes(std::vector<Lane>& lanes, const CarState& cars)
{
	for (auto& lane : lanes) {
		if (lane.vehicles.size() > 1) {
			// clang-format off
            #ifdef MERGESORT_IMPLEMENTATION
			Common::merge_sort(lane.vehicles,
							   0,
							   static_cast<int>(lane.vehicles.size()) - 1,
							   cars);

            #else
			Common::heap_sort(lane.vehicles, cars);

            #endif // !MERGESORT_IMPLEMENTATION
			// clang-format on
		}
	}
}

void apply_lane_changes(const LaneChange& change,
						std::vector<Lane>& lanes,
						CarState& cars)
{
	std::vector<int>& from = lanes[change.from].vehicles;
	std::vector<int>& to = lanes[change.to].vehicles;

	// TODO: replace with linear find
	auto it = std::find(from.begin(), from.end(), change.vehicle);

	if (it != from.end()) {
		from.erase(it);
		to.push_back(change.vehicle);

		cars.lane[change.vehicle] = change.to;
	}
}

void update_car_state(const Arguments& args, CarState& cars, std::vector<Lane>& lanes)
{
	// calculate IDM acceleration
	for (int laneId = 0; laneId < args.numLanes; ++laneId) {

		const Lane& lane = lanes[laneId];

		for (size_t k = 0; k < lane.vehicles.size(); ++k) {

			int vehicle = lane.vehicles[k];

			Neighbours neighbours = get_neighbours(lane, k);

			cars.acceleration[vehicle] =
				idm_acceleration(cars, vehicle, neighbours.leader);
		}
	}

	// update velocity
	// TODO: unroll this
	for (int i = 0; i < args.numCars; ++i) {

		cars.velocity[i] += cars.acceleration[i] * dt;

		if (cars.velocity[i] < 0.0)
			cars.velocity[i] = 0.0;
	}

	// update position
	// TODO: unroll and combine?
	for (int i = 0; i < args.numCars; ++i) {
		cars.position[i] += cars.velocity[i] * dt;
	}
}

void main_loop(const Arguments& args, CarState& cars,
			   std::vector<Lane>& lanes,
			   std::vector<LaneChange>& laneChanges,
			   CsvWriter& csv)
{
	laneChanges.clear();

	// decide lane changes
	for (int laneId = 0; laneId < args.numLanes; ++laneId) {
		const Lane& lane = lanes[laneId];

		// TODO: unroll this
		for (size_t k = 0; k < lane.vehicles.size(); ++k) {

			int vehicle = lane.vehicles[k];
			Neighbours current = get_neighbours(lane, k);

			// TODO: unroll this
			for (int dir : {-1, 1}) {

				int targetLane = laneId + dir;

				if (targetLane < 0 || targetLane >= args.numLanes)
					continue;

				Neighbours target = target_neighbours(
					lanes[targetLane], cars, cars.position[vehicle]);

				if (!mobil_safe(cars, vehicle, target.follower))
					continue;

				double gain = mobil_gain(cars,
										 vehicle,
										 current.leader,
										 current.follower,
										 target.leader,
										 target.follower);

				if (gain > LANE_CHANGE_THRESHOLD) {
					laneChanges.push_back({vehicle, laneId, targetLane});
					break;
				}
			}
		}
	}

	for (const LaneChange& change : laneChanges) {
		apply_lane_changes(change, lanes, cars);
	}
	sort_lanes(lanes, cars);

	update_car_state(args,cars, lanes);

	timestamp += dt;
}
