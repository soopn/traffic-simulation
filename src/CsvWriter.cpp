#include "CsvWriter.hpp"
#include <ostream>

CsvWriter::CsvWriter(const char* filepath)
{
    outFile.open(filepath);
    // outFile << "timestamp,car_id,velocity,heading,x,y" << std::endl;
    outFile << "timestamp,lane,car_id,velocity,position" << std::endl;
}

void CsvWriter::w(const char* words)
{
    outFile << words;
}

void CsvWriter::wl(const char* line)
{
    outFile << line << std::endl;
}
