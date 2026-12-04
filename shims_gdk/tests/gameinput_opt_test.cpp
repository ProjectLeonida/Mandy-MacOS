#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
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

const char* env_or_zero(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "0";
}

struct CountingBackend final : mac::Backend {
    void start(mac::Sink&) override {}
    void set_rumble(uint64_t, const mac::RumbleLevels& levels) override {
        std::lock_guard lock(mu);
        ++calls;
        last = levels;
    }
    bool battery(uint64_t, mac::BatteryInfo*) override { return false; }

    std::mutex mu;
    uint64_t calls = 0;
    mac::RumbleLevels last;
};

CountingBackend* g_backend = nullptr;
std::atomic<uint64_t> g_observed{0};
mac::RumbleLevels g_observed_last;

void observe(uint64_t, const mac::RumbleLevels& levels) {
    g_observed.fetch_add(1);
    g_observed_last = levels;
}

uint64_t backend_calls() {
    std::lock_guard lock(g_backend->mu);
    return g_backend->calls;
}

mac::RumbleLevels backend_last() {
    std::lock_guard lock(g_backend->mu);
    return g_backend->last;
}

bool same(const mac::RumbleLevels& a, const GameInputRumbleParams& b) {
    return a.low == b.lowFrequency && a.high == b.highFrequency && a.left_trigger == b.leftTrigger &&
           a.right_trigger == b.rightTrigger;
}

mac::PadState pad_of(uint32_t n) {
    mac::PadState s;
    s.buttons = GameInputGamepadA;
    s.lx = static_cast<float>(n % 1000000) / 1000000.0f;
    return s;
}

IGameInputDevice* device_of(IGameInput* input) {
    IGameInputReading* r = nullptr;
    if (input->GetCurrentReading(GameInputKindGamepad, nullptr, &r) != S_OK) return nullptr;
    IGameInputDevice* d = nullptr;
    r->GetDevice(&d);
    r->Release();
    return d;
}

void test_rumble(IGameInput* input, mac::Sink& sink, bool bench) {
    mac::PadDesc desc;
    desc.key = "opt:rumble";
    desc.name = "Rumble pad";
    desc.rumble_motors = GameInputRumbleLowFrequency | GameInputRumbleHighFrequency | GameInputRumbleLeftTrigger |
                         GameInputRumbleRightTrigger;
    const uint64_t handle = sink.connect(desc);
    sink.state(handle, pad_of(1), false);
    IGameInputDevice* device = device_of(input);
    check(device != nullptr, "the rumble pad is found");
    if (!device) return;

    GameInputRumbleParams first{0.5f, 0.25f, 0, 0};
    device->SetRumbleState(&first);
    check(backend_calls() == 1 && same(backend_last(), first), "the first level reaches the device at once");

    constexpr int kThreads = 8;
    const int kPerThread = bench ? 50000 : 20000;
    const uint64_t calls_before = backend_calls();
    const uint64_t observed_before = g_observed.load();
    const auto start = Clock::now();
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < kPerThread; ++i) {
                const float v = static_cast<float>((i * kThreads + t) % 997) / 997.0f;
                GameInputRumbleParams p{v, 1.0f - v, v * 0.5f, 0.125f};
                device->SetRumbleState(&p);
            }
        });
    }
    for (auto& t : threads) t.join();
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    GameInputRumbleParams final_levels{0.75f, 0.5f, 0.25f, 1.0f};
    device->SetRumbleState(&final_levels);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const uint64_t observed = g_observed.load() - observed_before;
    const uint64_t sent = backend_calls() - calls_before;
    check(same(backend_last(), final_levels), "after 8 threads of rumble changes the device holds the last level set");
    check(same(g_observed_last, final_levels), "the observer saw the last level");
    check(sent <= observed, "the device never gets more rumble calls than the observer");
    if (std::strcmp(env_or_zero("GTA6RT_GDK_INPUT_RUMBLE_COALESCE"), "0") == 0)
        check(sent == observed, "uncoalesced: every change reaches the device");
    else
        check(sent < observed / 4, "coalesced: the device gets a fraction of the changes");

    for (int round = 0; round < 50; ++round) {
        GameInputRumbleParams p{round / 50.0f, 0.5f, 0, 0};
        device->SetRumbleState(&p);
        std::this_thread::sleep_for(std::chrono::microseconds(round % 7 * 700));
        if (round == 49) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            check(same(backend_last(), p), "a burst ending at an odd moment still leaves its last level on the device");
        }
    }
    GameInputRumbleParams off{0, 0, 0, 0};
    device->SetRumbleState(&off);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    check(same(backend_last(), off), "rumble off reaches the device");

    std::printf("bench rumble coalesce=%s threads=%d set_calls=%llu device_calls=%llu wall_ms=%.1f ns_per_set=%.1f\n",
                env_or_zero("GTA6RT_GDK_INPUT_RUMBLE_COALESCE"), kThreads, static_cast<unsigned long long>(observed),
                static_cast<unsigned long long>(sent), wall_ms, wall_ms * 1e6 / (kThreads * kPerThread));
    device->Release();
    sink.disconnect(handle);
}

uint64_t walk(IGameInput* input, IGameInputDevice* filter, bool forward, IGameInputReading* from,
              std::vector<uint64_t>* stamps, HRESULT* end) {
    IGameInputReading* at = from;
    at->AddRef();
    uint64_t steps = 0;
    for (;;) {
        IGameInputReading* next = nullptr;
        const HRESULT hr = forward ? input->GetNextReading(at, GameInputKindGamepad, filter, &next)
                                   : input->GetPreviousReading(at, GameInputKindGamepad, filter, &next);
        at->Release();
        if (hr != S_OK) {
            *end = hr;
            return steps;
        }
        GameInputGamepadState s{};
        next->GetGamepadState(&s);
        if (stamps) stamps->push_back(static_cast<uint64_t>(s.leftThumbstickX * 1000000.0f + 0.5f));
        at = next;
        ++steps;
    }
}

void test_history(IGameInput* input, mac::Sink& sink, bool bench) {
    mac::PadDesc da, db;
    da.key = "opt:hist:a";
    da.name = "History A";
    db.key = "opt:hist:b";
    db.name = "History B";
    const uint64_t a = sink.connect(da);
    const uint64_t b = sink.connect(db);
    constexpr uint32_t kPushes = 200;
    for (uint32_t i = 1; i <= kPushes; ++i) sink.state(i % 3 ? a : b, pad_of(i), false);
    IGameInputReading* newest = nullptr;
    input->GetCurrentReading(GameInputKindGamepad, nullptr, &newest);
    IGameInputDevice* dev_a = nullptr;
    newest->GetDevice(&dev_a);
    IGameInputReading* first_a = nullptr;
    {
        IGameInputReading* r = nullptr;
        input->GetCurrentReading(GameInputKindGamepad, nullptr, &r);
        r->AddRef();
        IGameInputReading* at = r;
        for (;;) {
            IGameInputReading* prev = nullptr;
            if (input->GetPreviousReading(at, GameInputKindGamepad, nullptr, &prev) != S_OK) break;
            GameInputGamepadState s{};
            prev->GetGamepadState(&s);
            at->Release();
            at = prev;
            if (static_cast<uint32_t>(s.leftThumbstickX * 1000000.0f + 0.5f) == 1) break;
        }
        first_a = at;
        r->Release();
    }
    std::vector<uint64_t> fwd;
    HRESULT end = S_OK;
    walk(input, nullptr, true, first_a, &fwd, &end);
    bool in_order = fwd.size() >= kPushes - 1;
    for (size_t i = 0; in_order && i < kPushes - 1; ++i) in_order = fwd[i] == i + 2;
    check(in_order && end == GAMEINPUT_E_READING_NOT_FOUND,
          "walking forward across both pads visits every pushed reading in push order");
    std::vector<uint64_t> back;
    walk(input, nullptr, false, newest, &back, &end);
    bool reversed = back.size() >= kPushes - 1;
    for (size_t i = 0; reversed && i < kPushes - 1; ++i) reversed = back[i] == kPushes - 1 - i;
    check(reversed, "walking back from the newest visits the same readings in reverse");
    std::vector<uint64_t> only_a;
    walk(input, dev_a, false, newest, &only_a, &end);
    size_t pushed_a = 0;
    bool just_a = true;
    for (uint64_t v : only_a) {
        if (!v) continue;
        just_a = just_a && v % 3 != 0 && v < kPushes;
        ++pushed_a;
    }
    check(just_a && pushed_a == kPushes - 1 - (kPushes - 1) / 3, "walking one pad visits only that pad's readings");

    for (uint32_t i = 0; i < 300; ++i) {
        sink.state(a, pad_of(1000 + i), false);
        sink.state(b, pad_of(2000 + i), false);
    }
    IGameInputReading* next = nullptr;
    check(input->GetNextReading(first_a, GameInputKindGamepad, nullptr, &next) == GAMEINPUT_E_REFERENCE_READING_TOO_OLD,
          "a reference evicted from history is too old");
    first_a->Release();
    newest->Release();

    IGameInputReading* top = nullptr;
    input->GetCurrentReading(GameInputKindGamepad, nullptr, &top);
    const int rounds = bench ? 400 : 20;
    uint64_t steps = 0;
    const auto start = Clock::now();
    for (int i = 0; i < rounds; ++i) steps += walk(input, nullptr, false, top, nullptr, &end);
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    check(steps / rounds == 511, "a full backward walk of two 256-deep histories takes 511 steps");
    std::printf("bench history_search=%s get_previous_reading ns_per_step=%.1f (2 pads x 256 readings)\n",
                env_or_zero("GTA6RT_GDK_INPUT_HISTORY_SEARCH"), ns / steps);
    top->Release();
    dev_a->Release();
    sink.disconnect(a);
    sink.disconnect(b);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    GDK_TEST_REGISTER();
    auto create = reinterpret_cast<CreateFn>(rt::shims::find("gameinput.dll", "#1"));
    check(create != nullptr, "gameinput.dll!#1 is served");
    if (!create) return 1;
    const bool bench = argc == 2 && std::strcmp(argv[1], "bench") == 0;
    SetEnvironmentVariableA("LEONIDA_INPUT_SCRIPT", nullptr);
    SetEnvironmentVariableA("GTA6RT_INPUT", "test");
    SetEnvironmentVariableA("GTA6RT_KEYBOARD_PAD", "off");
    SetEnvironmentVariableA("GTA6RT_RUMBLE", nullptr);
    auto backend = std::make_unique<CountingBackend>();
    g_backend = backend.get();
    mac::set_backend(std::move(backend));
    mac::set_rumble_observer(&observe);
    IGameInput* input = nullptr;
    check(create(reinterpret_cast<void**>(&input)) == S_OK && input, "GameInputCreate returns an instance");
    if (!input) return 1;
    mac::Sink& sink = mac::sink();
    test_history(input, sink, bench);
    test_rumble(input, sink, bench);
    std::printf("%d failure(s)\n", g_failed);
    return g_failed ? 1 : 0;
}
