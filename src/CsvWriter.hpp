#pragma once
#include <fstream>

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
	/**
	 * @brief writes to csv file, ending in newline
	 *
	 * @param line string of words to write, without newline unless 2 are
	 * desired
	 */
	void wl(const char* line);

private:
	std::ofstream outFile;
};
