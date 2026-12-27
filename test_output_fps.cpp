#include "output_fps.h"
#include <cassert>
#include <initializer_list>

int main() {
    int fps = 45;
    for (auto input : {"", "0", "-1", "abc", "30fps", "29.97", "1000000001", "99999999999"}) {
        assert(!parse_output_fps(input, fps));
        assert(fps == 45);
    }
    assert(parse_output_fps("30", fps) && fps == 30);
    assert(parse_output_fps("60", fps) && fps == 60);
}
