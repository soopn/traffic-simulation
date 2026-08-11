#include <CsvWriter.hpp>
#include <CarState.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

const char* OUT_FILE = "output.csv";
const int NUM_CARS = 10;
const double MAX_ACCELERATION = 1.0f;
const double TARGET_DECELERATION = 1.5f;
const double TARGET_VELOCITY = 30.f;
const double MIN_GAP = 2.f;
const double MIN_TIME = 1.f;
const double MODEL_EXP = 4.f;
const uint64_t END_TIME = 100;

uint64_t timestamp = 0;
int dt = 1;
const double START_POSITIONS[] = {0.0f,
								  100.0f,
								  200.0f,
								  300.0f,
								  400.0f,
								  500.0f,
								  600.0f,
								  700.0f,
								  800.0f,
								  900.0f};
const double START_VELOCITIES[] = {
	20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 00.0f};

double model_desired_gap(double velocity, double deltaVelocity);
double model_idm(double velocity, double deltaVelocity, double gap);
void write_car_data(CsvWriter& csv,
					const uint64_t timestamp,
					std::vector<double>& positions,
					std::vector<double>& velocities,
					std::vector<double>& accelerations);

int main(int argc, char* argv[])
{
	// For logging and visualising
	CsvWriter csv = CsvWriter(OUT_FILE);

	// Initialisation
	CarState cars = {.position = std::vector<double>(),
					 .velocity = std::vector<double>(),
					 .acceleration = std::vector<double>()};
	cars.position.reserve(NUM_CARS);
	cars.velocity.reserve(NUM_CARS);
	cars.acceleration.reserve(NUM_CARS);

	for (int i = 0; i < NUM_CARS; i++) {
		cars.position.push_back(START_POSITIONS[i]);
		cars.velocity.push_back(START_VELOCITIES[i]);
		cars.acceleration.push_back(0.f);
	}
	write_car_data(
		csv, timestamp, cars.position, cars.velocity, cars.acceleration);

	while (timestamp < END_TIME) {
		timestamp += dt;

		// free car
		cars.acceleration[NUM_CARS - 1] =
			MAX_ACCELERATION *
			(1 - pow(cars.velocity[NUM_CARS - 1] / TARGET_VELOCITY, MODEL_EXP));
		cars.velocity[NUM_CARS - 1] += cars.acceleration[NUM_CARS - 1] * dt;
		if (cars.velocity[NUM_CARS - 1] < 0.f)
			cars.velocity[NUM_CARS - 1] = 0.f;

		cars.position[NUM_CARS - 1] += cars.velocity[NUM_CARS - 1] * dt;

		// follower cars
		for (int i = NUM_CARS - 2; i >= 0; i--) {
			// double curPosition = cars.position[i];
			// double curAcceleration = cars.acceleration[i];
			double curVelocity = cars.velocity[i];

			uint64_t leader = i + 1;

			double gap = cars.position[leader] - cars.position[i];
			double deltaVelocity = cars.velocity[i] - cars.velocity[leader];

			cars.acceleration[i] = model_idm(curVelocity, deltaVelocity, gap);

			cars.velocity[i] += cars.acceleration[i] * dt;
			if (cars.velocity[i] < 0.f)
				cars.velocity[i] = 0.f;

			cars.position[i] += cars.velocity[i] * dt;
		}

		write_car_data(
			csv, timestamp, cars.position, cars.velocity, cars.acceleration);
	}

	return 0;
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

void write_car_data(CsvWriter& csv,
					const uint64_t timestamp,
					std::vector<double>& positions,
					std::vector<double>& velocities,
					std::vector<double>& accelerations)
{
	for (int i = 0; i < NUM_CARS; i++) {
		csv.wl(timestamp, i, velocities[i], positions[i]);
	}
}
