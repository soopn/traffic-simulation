#include <Common.hpp>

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
