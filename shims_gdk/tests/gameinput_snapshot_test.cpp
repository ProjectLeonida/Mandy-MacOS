#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "gameinput_abi.h"
#include "gameinput_backend.h"
#include <gta6rt/shims.h>

#include "shims.h"

using namespace gi;
namespace mac = rt::gameinput_mac;

namespace {

using Clock = std::chrono::steady_clock;
using CreateFn = HRESULT(WINAPI*)(void**);

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok   " : "FAIL ", what);
    if (!ok) ++g_failed;
}

mac::PadState pad_of(uint32_t n) {
    mac::PadState s;
    s.buttons = (n & 1) ? GameInputGamepadA : 0;
    s.lx = static_cast<float>(n % 1000000) / 1000000.0f;
    s.lt = 0.25f;
    return s;
}

uint32_t value_of(const GameInputGamepadState& s) {
    return static_cast<uint32_t>(s.leftThumbstickX * 1000000.0f + 0.5f);
}

HRESULT current(IGameInput* input, IGameInputDevice* device, GameInputGamepadState* state, uint64_t* seq,
                IGameInputDevice** from = nullptr) {
    IGameInputReading* r = nullptr;
    const HRESULT hr = input->GetCurrentReading(GameInputKindGamepad, device, &r);
    if (hr != S_OK) return hr;
    r->GetGamepadState(state);
    if (seq) *seq = r->GetSequenceNumber(GameInputKindGamepad);
    if (from) r->GetDevice(from);
    r->Release();
    return hr;
}

int run(CreateFn create, bool bench_only) {
    IGameInput* input = nullptr;
    check(create(reinterpret_cast<void**>(&input)) == S_OK && input, "GameInputCreate returns an instance");
    if (!input) return 1;
    mac::Sink& sink = mac::sink();
    GameInputGamepadState s{};
    check(current(input, nullptr, &s, nullptr) == GAMEINPUT_E_READING_NOT_FOUND, "no device: no reading");

    mac::PadDesc da;
    da.key = "snap:a";
    da.name = "Pad A";
    mac::PadDesc db;
    db.key = "snap:b";
    db.name = "Pad B";
    const uint64_t a = sink.connect(da);
    sink.state(a, pad_of(3), false);
    IGameInputDevice* dev_a = nullptr;
    check(current(input, nullptr, &s, nullptr, &dev_a) == S_OK && value_of(s) == 3 && dev_a, "pad A's reading wins");
    const uint64_t b = sink.connect(db);
    sink.state(b, pad_of(5), false);
    IGameInputDevice* dev_b = nullptr;
    check(current(input, nullptr, &s, nullptr, &dev_b) == S_OK && value_of(s) == 5 && dev_b && dev_b != dev_a,
          "the newest non-idle reading wins across devices");
    check(current(input, dev_a, &s, nullptr) == S_OK && value_of(s) == 3, "pad A asked by name answers its own reading");
    sink.state(b, mac::PadState{}, false);
    check(current(input, nullptr, &s, nullptr) == S_OK && value_of(s) == 3,
          "a non-idle pad wins over a newer idle reading");
    sink.disconnect(a);
    check(current(input, dev_a, &s, nullptr) == GAMEINPUT_E_DEVICE_DISCONNECTED, "a disconnected pad asked by name");
    check(current(input, nullptr, &s, nullptr) == S_OK && value_of(s) == 0 && s.buttons == 0,
          "with pad A gone the idle pad B answers");
    sink.connect(da);
    check(current(input, dev_a, &s, nullptr) == S_OK && value_of(s) == 0, "a reconnected pad starts idle");
    IGameInputDevice* unknown = reinterpret_cast<IGameInputDevice*>(&s);
    check(current(input, unknown, &s, nullptr) == GAMEINPUT_E_DEVICE_NOT_FOUND, "an unknown device is not found");

    if (!bench_only) {
        constexpr uint32_t kWrites = 100000;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> reads{0}, bad{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&, t] {
                uint64_t last_seq_a = 0, last_seq_b = 0;
                uint64_t n = 0;
                while (!stop.load()) {
                    IGameInputDevice* asked = t == 0 ? nullptr : t == 1 ? dev_a : dev_b;
                    GameInputGamepadState st{};
                    uint64_t seq = 0;
                    const HRESULT hr = current(input, asked, &st, &seq);
                    if (hr == S_OK) {
                        if (st.leftTrigger != 0.25f && !(st.buttons == 0 && value_of(st) == 0)) bad.fetch_add(1);
                        uint64_t& last = t == 2 ? last_seq_b : last_seq_a;
                        if (t != 0) {
                            if (seq < last) bad.fetch_add(1);
                            last = seq;
                        }
                    } else if (hr != GAMEINPUT_E_DEVICE_DISCONNECTED && hr != GAMEINPUT_E_READING_NOT_FOUND) {
                        bad.fetch_add(1);
                    }
                    ++n;
                }
                reads.fetch_add(n);
            });
        }
        for (uint32_t i = 1; i <= kWrites; ++i) {
            sink.state(i & 1 ? a : b, pad_of(i), false);
            if (i % 20000 == 0) {
                sink.disconnect(a);
                sink.connect(da);
            }
        }
        sink.state(a, pad_of(kWrites + 2), false);
        stop.store(true);
        for (auto& r : readers) r.join();
        check(bad.load() == 0, "4 readers during 100000 writes and reconnects: every reading is one that was pushed, "
                               "per-device sequence numbers never go back");
        check(current(input, dev_a, &s, nullptr) == S_OK && value_of(s) == kWrites + 2, "the last write is current");
        std::printf("stress reads=%llu\n", static_cast<unsigned long long>(reads.load()));
    }

    {
        constexpr uint64_t kPolls = 1000000;
        uint64_t sum = 0;
        const auto start = Clock::now();
        for (uint64_t i = 0; i < kPolls; ++i) {
            current(input, nullptr, &s, nullptr);
            sum += s.buttons;
        }
        const double idle = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / kPolls;
        std::atomic<bool> stop{false};
        std::thread writer([&] {
            uint32_t i = 0;
            while (!stop.load()) {
                sink.state(a, pad_of(++i), false);
                std::this_thread::sleep_for(std::chrono::microseconds(250));
            }
        });
        const auto start2 = Clock::now();
        for (uint64_t i = 0; i < kPolls; ++i) {
            current(input, nullptr, &s, nullptr);
            sum += s.buttons;
        }
        const double busy = std::chrono::duration<double, std::nano>(Clock::now() - start2).count() / kPolls;
        stop.store(true);
        writer.join();
        std::printf("bench snapshot=%s get_current_reading ns_per_poll idle=%.1f with_4khz_writer=%.1f (%llu)\n",
                    std::getenv("GTA6RT_GDK_INPUT_SNAPSHOT") ? std::getenv("GTA6RT_GDK_INPUT_SNAPSHOT") : "0", idle, busy,
                    static_cast<unsigned long long>(sum & 1));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    GDK_TEST_REGISTER();
    auto create = reinterpret_cast<CreateFn>(rt::shims::find("gameinput.dll", "#1"));
    check(create != nullptr, "gameinput.dll!#1 is served");
    if (!create) return 1;
    SetEnvironmentVariableA("LEONIDA_INPUT_SCRIPT", nullptr);
    SetEnvironmentVariableA("GTA6RT_INPUT", "test");
    SetEnvironmentVariableA("GTA6RT_KEYBOARD_PAD", "off");
    const int early = run(create, argc == 2 && std::strcmp(argv[1], "bench") == 0);
    std::printf("%d failure(s)\n", g_failed);
    return early || g_failed ? 1 : 0;
}
