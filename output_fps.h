#pragma once

#include <cstdlib>

inline bool parse_output_fps(const char* text, int& fps) {
    if (*text < '0' || *text > '9') return false;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    // Frame duration is an integer number of nanoseconds.
    if (*end != '\0' || value <= 0 || value > 1000000000L) return false;
    fps = static_cast<int>(value);
    return true;
}
