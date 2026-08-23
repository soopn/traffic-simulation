#pragma once
#include <vector>
#include <CarState.hpp>

namespace Common {

// TODO: compare with heap sort or some inplace sort
// the heap will kill me
void merge(std::vector<int>& array,
		   int left,
		   int mid,
		   int right,
		   const CarState& cars);

void merge_sort(std::vector<int>& array,
				int left,
				int right,
				const CarState& cars);

void heapify(std::vector<int>& array, int n, int i, const CarState& cars);

void heap_sort(std::vector<int>& array, const CarState& cars);

} // namespace Common
