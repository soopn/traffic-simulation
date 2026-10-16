#include "Common.hpp"
#include <vector>

int Common::find_vehicle(std::vector<int>& vehicles, int targetCarId)
{
    for (unsigned long i = 0; i < vehicles.size(); i++) {
        if (vehicles[i] == targetCarId) {
            return i;
        }
    }

    return -1;
}

void Common::merge(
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

    // merge
    while (i + 3 < n1) {
        array[k++] = L[i++];
        array[k++] = L[i++];
        array[k++] = L[i++];
        array[k++] = L[i++];
    }

    // remainder
    while (i < n1)
        array[k++] = L[i++];

    // merge
    while (j + 3 < n2) {
        array[k++] = R[j++];
        array[k++] = R[j++];
        array[k++] = R[j++];
        array[k++] = R[j++];
    }

    while (j < n2)
        array[k++] = R[j++];
}

void Common::merge_sort(std::vector<int>& array,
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

void Common::heapify(std::vector<int>& array,
                     int n,
                     int i,
                     const CarState& cars)
{
    int largest = i;

    int l = 2 * i + 1;
    int r = 2 * i + 2;

    // Compare vehicle positions
    if (l < n && cars.position[array[l]] > cars.position[array[largest]]) {
        largest = l;
    }

    if (r < n && cars.position[array[r]] > cars.position[array[largest]]) {
        largest = r;
    }

    if (largest != i) {
        std::swap(array[i], array[largest]);

        heapify(array, n, largest, cars);
    }
}

void Common::heap_sort(std::vector<int>& array, const CarState& cars)
{
    int n = static_cast<int>(array.size());

    // Build max heap
    for (int i = n / 2 - 1; i >= 0; --i) {
        heapify(array, n, i, cars);
    }

    // Extract elements
    for (int i = n - 1; i > 0; --i) {
        std::swap(array[0], array[i]);

        heapify(array, i, 0, cars);
    }
}

size_t Common::round_to(int num, int multiple)
{
    if (multiple == 0)
        return num;

    int remainder = abs(num) % multiple;
    if (remainder == 0)
        return num;

    if (num < 0)
        return -(abs(num) - remainder);
    else
        return num + multiple - remainder;
}
