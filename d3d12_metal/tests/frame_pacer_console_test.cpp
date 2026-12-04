// Standalone check of the Metal copy of frame_pacer.h (GTA6RT_FRAME_STATS=console and unset). Build and run:
//   clang++ -std=c++20 -I port/d3d12_metal/src port/d3d12_metal/tests/frame_pacer_console_test.cpp -o /tmp/fp_test &&
//   /tmp/fp_test && GTA6RT_FRAME_STATS=console /tmp/fp_test
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "frame_pacer.h"

extern "C" std::uint64_t gta6rt_time_qpc(void) { return 5'000'000'000ull; }

namespace {
int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}
template <class T> T at(const std::uint8_t* base, std::size_t offset) {
    T v;
    std::memcpy(&v, base + offset, sizeof v);
    return v;
}
}  // namespace

int main() {
    using namespace leonida;
    const bool console = frame_stats_console();
    std::printf("frame_pacer_console_test: GTA6RT_FRAME_STATS=%s\n", console ? "console" : "unset");
    ManualFrameClock clock;
    FramePacer pacer(clock);
    check(pacer.set_frame_interval(33333, 3, 0) == pacer_hr::ok, "SetFrameIntervalX(33333 us, period 3)");
    check(pacer.schedule_frame_event(frame_event_origin, 0, 0) == pacer_hr::ok, "ScheduleFrameEventX(origin)");
    clock.advance_us(40000);
    std::uint64_t token = 0;
    check(pacer.wait_frame_event(frame_event_origin, 0, 0, &token) == pacer_hr::ok && token == 1, "first origin wait gives token 1");
    clock.advance_us(380000);
    pacer.commit_present_token(token, 2);
    clock.advance_us(40000);

    std::uint8_t out[8][56];
    std::memset(out, 0xee, sizeof out);
    std::uint32_t count = 8;
    const std::int32_t hr = pacer.get_frame_statistics(token, 0x11100, &count, reinterpret_cast<FrameStatistic*>(out));
    if (!console) {
        check(hr == pacer_hr::false_ && count == 0, "unset: the title's mask 0x11100 matches nothing (S_FALSE, count 0), as before");
        SteadyFrameClock real;
        FramePacer p2(real);
        p2.set_frame_interval(1000000, 1, 0);
        p2.schedule_frame_event(frame_event_origin, 0, 0);
        std::uint64_t t2 = 0;
        check(p2.wait_frame_event(frame_event_origin, 5, 0, &t2) == pacer_hr::timeout, "unset: a timed-out wait is WAIT_TIMEOUT, as before");
        return g_failures ? 1 : 0;
    }
    check(hr == pacer_hr::ok && count == 6, "console: render, present and display for two planes = 6 entries, S_OK");
    int renders = 0, presents = 0, displays = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t type = at<std::uint32_t>(out[i], 0);
        if (type == 0x100) {
            ++renders;
            check(at<std::uint64_t>(out[i], 24) > 3'000'000 && at<std::uint64_t>(out[i], 24) < 4'200'000,
                  "render: busy duration is the frame's origin-to-present time in 10 MHz ticks (about 0.38 s)");
        } else if (type == 0x1000) {
            ++presents;
            check(out[i][9] == 2 && at<std::uint16_t>(out[i], 42) == 3, "present: plane count 2, swap mask 3");
        } else if (type == 0x10000) {
            ++displays;
            check(at<std::uint64_t>(out[i], 24) >= at<std::uint64_t>(out[i], 16) - 1, "display: flip time at or after the vsync time");
        }
    }
    check(renders == 2 && presents == 2 && displays == 2, "two entries of each type, one per plane");
    check(at<std::uint32_t>(out[0], 4) == 0 && out[count][0] == 0xee, "an entry is written whole (zero padding) and the next one past the count is not touched");

    count = 2;
    check(pacer.get_frame_statistics(token, 0x11100, &count, reinterpret_cast<FrameStatistic*>(out)) == pacer_hr::ok && count == 2,
          "a short list is filled and the count says how many were written");
    count = 8;
    check(pacer.get_frame_statistics(token, 0x2, &count, reinterpret_cast<FrameStatistic*>(out)) == pacer_hr::ok && count == 1 &&
              at<std::uint32_t>(out[0], 0) == 0x2 && at<std::uint32_t>(out[0], 8) == 0 &&
              at<std::uint64_t>(out[0], 32) >= at<std::uint64_t>(out[0], 16),
          "event: the origin entry, wait return not before the wait call");
    count = 8;
    check(pacer.get_frame_statistics(token, 0x1, &count, reinterpret_cast<FrameStatistic*>(out)) == pacer_hr::ok && count == 1 &&
              at<std::uint32_t>(out[0], 8) == 33333 && at<std::uint32_t>(out[0], 12) == 3,
          "interval: length 33333 us, period 3");
    count = 8;
    check(pacer.get_frame_statistics(token + 5, 0x11100, &count, reinterpret_cast<FrameStatistic*>(out)) == pacer_hr::invalid_arg,
          "a token that was never issued is E_INVALIDARG");
    count = 8;
    check(pacer.get_frame_statistics(token, 0x7, &count, reinterpret_cast<FrameStatistic*>(out)) == pacer_hr::invalid_arg,
          "a type outside the numbering is E_INVALIDARG");
    std::uint64_t second = 0;
    clock.advance_us(40000);
    pacer.wait_frame_event(frame_event_origin, 0, 0, &second);
    count = 8;
    check(pacer.get_frame_statistics(second, 0x11100, &count, reinterpret_cast<FrameStatistic*>(out)) == pacer_hr::false_ && count == 0,
          "a frame with nothing happened yet is S_FALSE, count 0");
    count = 0;
    check(pacer.get_frame_statistics(token, 0x11100, &count, nullptr) == pacer_hr::ok && count == 6, "a null list reports the count");

    SteadyFrameClock real;
    FramePacer p2(real);
    p2.set_frame_interval(1000000, 1, 0);
    p2.schedule_frame_event(frame_event_origin, 0, 0);
    std::uint64_t t2 = 0;
    check(p2.wait_frame_event(frame_event_origin, 5, 0, &t2) == pacer_hr::false_ && t2 == 0, "console: a timed-out wait is S_FALSE and leaves the token alone");
    check(p2.wait_frame_event(frame_event_origin, 5, frame_wait_flag_token_on_timeout, &t2) == pacer_hr::false_ && t2 != 0,
          "console: with the early-token flag it is S_FALSE with a token");
    return g_failures ? 1 : 0;
}
