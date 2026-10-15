#pragma once
#include <fstream>
#include <ostream>

class CsvWriter
{
public:
	CsvWriter(const char* filepath);

	/**
	 * @brief writes to csv file
	 *
	 * @param words string of words to write to file
	 */
	void w(const char* words);

	template <typename First, typename... Rest>
	void w(const First& first, const Rest&... rest)
	{
		outFile << first << ',';
		w(rest...); // Recursive call to unpack the remaining arguments
	}
	// base case for recursive call
	void w() {}

	/**
	 * @brief writes to csv file, ending in newline
	 *
	 * @param line string of words to write, without newline unless 2 are
	 * desired
	 */
	void wl(const char* line);

	template <typename First, typename... Strings>
	void wl(First arg, const Strings&... rest)
	{
		outFile << arg << ",";
		w(rest...);
		outFile << std::endl;
	}

private:
	std::ofstream outFile;
};
