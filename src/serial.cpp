#include <CsvWriter.hpp>
#include <CarState.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string>
#include <iostream>
#include <chrono>

struct Arguments
{
	uint64_t numCars;
	int numLanes;
    uint64_t maxTime;
};

const char* OUT_FILE = "output.csv";
const uint64_t END_TIME = 100;

const int NUM_CARS = 100;
const int NUM_LANES = 3;
const double MAX_ACCELERATION = 3.0f;
const double TARGET_DECELERATION = 1.5f;
const double TARGET_VELOCITY = 30.f;
const double MIN_GAP = 2.f;
const double MIN_TIME = 1.f;
const double MODEL_EXP = 4.f;
const double POLITENESS = 0.5;
const double LANE_CHANGE_THRESHOLD = 0.2;
const double SAFE_BRAKING = 4.0;

double timestamp = 0.0;
const double dt = 0.1;

Arguments parse_args(const int& argc, char** argv);
CarState init_cars(Arguments args);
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
void merge(std::vector<int>& array,
		   int left,
		   int mid,
		   int right,
		   const CarState& cars);
void merge_sort(std::vector<int>& array,
				int left,
				int right,
				const CarState& cars);
void sort_lanes(std::vector<Lane>& lanes, const CarState& cars);
void main_loop(const Arguments args,
			   CarState& cars,
			   std::vector<Lane>& lanes,
			   std::vector<LaneChange>& laneChanges);

int main(int argc, char* argv[])
{
	const Arguments args = parse_args(argc, argv);

	// For logging and visualising
	CsvWriter csv = CsvWriter(OUT_FILE);

	CarState cars = init_cars(args);
	std::vector<LaneChange> laneChanges;

	std::vector<Lane> lanes(args.numLanes);
	for (int i = 0; i < args.numCars; ++i) {
		lanes[0].vehicles.push_back(i);
		cars.lane[i] = 0;
	}

	// place all cars in lane 0
	for (int i = 0; i < args.numCars; i++) {
		lanes[0].vehicles.push_back(i);
		cars.lane.push_back(0);
	}

	auto start = std::chrono::high_resolution_clock::now();
	while (timestamp < args.maxTime) {
		main_loop(args, cars, lanes, laneChanges);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> duration = end - start;

	std::cout << "Runtime Loop Duration: " << duration.count() << " seconds"
			  << std::endl;
	return 0;
}

Arguments parse_args(const int& argc, char** argv)
{
	Arguments args;

	if (argc == 1) {
		args.numCars = NUM_CARS;
		args.numLanes = NUM_LANES;
	} else if (argc == 4) {
		args.numCars = std::stoi(argv[1]);
		args.numLanes = std::stoi(argv[2]);
		args.maxTime = std::stoi(argv[3]);
	} else {
		std::cout << "Usage: ./serial [num cars] [num lanes]" << std::endl;
		exit(-1);
	}
	return args;
}

CarState init_cars(Arguments args)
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

double model_desired_gap(double velocity, double deltaVelocity)
{
	return MIN_GAP + velocity * MIN_TIME +
		   (velocity * deltaVelocity) /
			   (2 * std::sqrt(MAX_ACCELERATION * TARGET_DECELERATION));
}

double model_idm(double velocity, double deltaVelocity, double gap)
{
	double desiredGap = model_desired_gap(velocity, deltaVelocity);

	double vFree =
		MAX_ACCELERATION * (1 - pow(velocity / TARGET_VELOCITY, MODEL_EXP));
	double vInteraction = -MAX_ACCELERATION * pow(desiredGap / gap, 2.f);
	double result = vFree + vInteraction;

	return result;
}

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

void merge(
	std::vector<int>& array, int left, int mid, int right, const CarState& cars)
{
	int n1 = mid - left + 1;
	int n2 = right - mid;

	std::vector<int> L(n1);
	std::vector<int> R(n2);

	for (int i = 0; i < n1; ++i)
		L[i] = array[left + i];

	for (int j = 0; j < n2; ++j)
		R[j] = array[mid + 1 + j];

	int i = 0;
	int j = 0;
	int k = left;

	while (i < n1 && j < n2) {
		if (cars.position[L[i]] <= cars.position[R[j]]) {
			array[k] = L[i];
			++i;
		} else {
			array[k] = R[j];
			++j;
		}

		++k;
	}

	while (i < n1) {
		array[k] = L[i];
		++i;
		++k;
	}

	while (j < n2) {
		array[k] = R[j];
		++j;
		++k;
	}
}

// TODO: compare with heap sort or some inplace sort
// the heap will kill me
void merge_sort(std::vector<int>& array,
				int left,
				int right,
				const CarState& cars)
{
	if (left >= right)
		return;

	int mid = left + (right - left) / 2;

	merge_sort(array, left, mid, cars);
	merge_sort(array, mid + 1, right, cars);

	merge(array, left, mid, right, cars);
}

void sort_lanes(std::vector<Lane>& lanes, const CarState& cars)
{
	for (auto& lane : lanes) {
		if (lane.vehicles.size() > 1) {
			merge_sort(lane.vehicles,
					   0,
					   static_cast<int>(lane.vehicles.size()) - 1,
					   cars);
		}
	}
}

int binary_search(std::vector<int>& array, int value)
{
	int low = 0;
	int high = array.size() - 1;
	while (low <= high) {
		int mid = low + (high - low) / 2;

		if (array[mid] == value)
			return mid;

		if (array[mid] < value)
			low = mid + 1;
		else
			high = mid - 1;
	}

	return -1;
}

void main_loop(const Arguments args,
			   CarState& cars,
			   std::vector<Lane>& lanes,
			   std::vector<LaneChange>& laneChanges)
{
	laneChanges.clear();

	// decide lane changes
	for (int laneId = 0; laneId < args.numLanes; ++laneId) {
		const Lane& lane = lanes[laneId];

		for (size_t k = 0; k < lane.vehicles.size(); ++k) {

			int vehicle = lane.vehicles[k];
			Neighbours current = get_neighbours(lane, k);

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

	// apply lane changes
	for (const LaneChange& change : laneChanges) {

		std::vector<int>& from = lanes[change.from].vehicles;
		std::vector<int>& to = lanes[change.to].vehicles;

		auto it = std::find(from.begin(), from.end(), change.vehicle);

		if (it != from.end()) {
			from.erase(it);
			to.push_back(change.vehicle);

			cars.lane[change.vehicle] = change.to;
		}
	}

	sort_lanes(lanes, cars);

	// calculate IDM acceleration
	for (int laneId = 0; laneId < NUM_LANES; ++laneId) {

		const Lane& lane = lanes[laneId];

		for (size_t k = 0; k < lane.vehicles.size(); ++k) {

			int vehicle = lane.vehicles[k];

			Neighbours neighbours = get_neighbours(lane, k);

			cars.acceleration[vehicle] =
				idm_acceleration(cars, vehicle, neighbours.leader);
		}
	}

	// update velocity
	for (int i = 0; i < args.numCars; ++i) {

		cars.velocity[i] += cars.acceleration[i] * dt;

		if (cars.velocity[i] < 0.0)
			cars.velocity[i] = 0.0;
	}

	// update position
	for (int i = 0; i < args.numCars; ++i) {
		cars.position[i] += cars.velocity[i] * dt;
	}

	timestamp += dt;
}
