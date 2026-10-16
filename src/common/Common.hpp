#pragma once
#include <vector>
#include "CarState.hpp"

struct Arguments
{
    int numLanes;
    int numCars;
    int maxTime;
};

namespace Common {

/**
 * @brief get the index of the car_id in the array
 *
 * @param vehicles array of car ids
 * @param targetCarId desired car ID to be found
 * @return index of the desired car
 */
int find_vehicle(std::vector<int>& vehicles, int targetCarId);

/**
 * @brief helper function for merge sort to merge 2 arrays
 *
 * @param array parent array
 * @param left left index
 * @param mid midpoint of left and right
 * @param right right index
 * @param cars state of all cars in program
 */
void merge(std::vector<int>& array,
           int left,
           int mid,
           int right,
           const CarState& cars);

/**
 * @brief sort an array based on the position of cars
 *
 * @param array array to be sorted
 * @param left left index subarray
 * @param right right index subarray
 * @param cars state of all cars in program
 */
void merge_sort(std::vector<int>& array,
                int left,
                int right,
                const CarState& cars);

/**
 * @brief turn a given array into a heap
 *
 * @param array input array
 * @param n size of array
 * @param i current index in tree
 * @param cars state of all cars in program
 */
void heapify(std::vector<int>& array, int n, int i, const CarState& cars);

void heap_sort(std::vector<int>& array, const CarState& cars);

/**
 * @brief rounds the num to the next multiple
 *
 * @param num input number
 * @param multiple desired next multiple
 * @return result of rounding
 */
size_t round_to(int num, int multiple);

} // namespace Common
