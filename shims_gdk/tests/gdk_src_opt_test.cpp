#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <XAsync.h>
#include <XAsyncProvider.h>
#include <XTaskQueue.h>

#include <gta6rt/shims.h>

#include "shims.h"

namespace rt::shims {
long xgameruntime_user_open_handles();
}

namespace {

using Clock = std::chrono::steady_clock;

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok   " : "FAIL ", what);
    if (!ok) ++g_failed;
}

const char* env_or_zero(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "0";
}

using Handle = void*;
struct BlobInfo {
    const char* name;
    uint32_t size;
};
struct Blob {
    BlobInfo info;
    uint8_t* data;
};

constexpr GUID kUserClass = {0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}};
constexpr GUID kSaveClass = {0x704c3f58, 0xe629, 0x4cc2, {0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2}};

using Query = HRESULT(WINAPI*)(const GUID*, REFIID, void**);
using Fn = void*;
Fn slot(void* obj, int index) { return (*static_cast<Fn* const*>(obj))[index]; }
template <class F> F at(void* obj, int index) { return reinterpret_cast<F>(slot(obj, index)); }

using AddAsync = HRESULT(STDMETHODCALLTYPE*)(void*, uint32_t, XAsyncBlock*);
using AddResult = HRESULT(STDMETHODCALLTYPE*)(void*, XAsyncBlock*, Handle*);
using Dup = HRESULT(STDMETHODCALLTYPE*)(void*, Handle, Handle*);
using CloseUser = void(STDMETHODCALLTYPE*)(void*, Handle);
using Compare = int(STDMETHODCALLTYPE*)(void*, Handle, Handle);
using GetBool = HRESULT(STDMETHODCALLTYPE*)(void*, Handle, bool*);

using Init = HRESULT(STDMETHODCALLTYPE*)(void*, Handle, const char*, bool, Handle*);
using Close = void(STDMETHODCALLTYPE*)(void*, Handle);
using Create = HRESULT(STDMETHODCALLTYPE*)(void*, Handle, const char*, Handle*);
using Read = HRESULT(STDMETHODCALLTYPE*)(void*, Handle, const char**, uint32_t*, size_t, Blob*);
using Write = HRESULT(STDMETHODCALLTYPE*)(void*, Handle, const char*, const uint8_t*, size_t);
using Submit = HRESULT(STDMETHODCALLTYPE*)(void*, Handle);

Handle add_user(void* user) {
    XAsyncBlock add{};
    Handle h = nullptr;
    if (at<AddAsync>(user, 7)(user, 0x01, &add) != S_OK) return nullptr;
    XAsyncGetStatus(&add, true);
    at<AddResult>(user, 8)(user, &add, &h);
    return h;
}

void test_user(Query query, bool bench) {
    void* user = nullptr;
    check(query(&kUserClass, kUserClass, &user) == S_OK && user, "XUserImpl is served");
    if (!user) return;
    Handle h = add_user(user);
    check(h != nullptr, "the default user is added");
    if (!h) return;
    const long base = rt::shims::xgameruntime_user_open_handles();
    std::atomic<uint64_t> bad{0};
    const int threads = 8;
    const int per = bench ? 100000 : 20000;
    auto worker = [&](int n) {
        std::vector<Handle> held;
        for (int i = 0; i < n; ++i) {
            Handle d = nullptr;
            if (at<Dup>(user, 3)(user, h, &d) != S_OK || !d) {
                bad.fetch_add(1);
                continue;
            }
            bool guest = true;
            if (at<Compare>(user, 5)(user, d, h) != 0 || at<GetBool>(user, 13)(user, d, &guest) != S_OK || guest)
                bad.fetch_add(1);
            held.push_back(d);
            if (held.size() == 8) {
                for (Handle x : held) at<CloseUser>(user, 4)(user, x);
                held.clear();
            }
        }
        for (Handle x : held) at<CloseUser>(user, 4)(user, x);
    };
    const auto start1 = Clock::now();
    worker(per);
    const double one = std::chrono::duration<double, std::nano>(Clock::now() - start1).count() / per;
    const auto start = Clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, per);
    for (auto& t : pool) t.join();
    const double wall = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    check(bad.load() == 0, "8 threads duplicating, comparing, querying and closing handles: every call succeeds");
    check(rt::shims::xgameruntime_user_open_handles() == base, "every duplicate was closed: the open count is back");
    Handle d = nullptr;
    at<Dup>(user, 3)(user, h, &d);
    at<CloseUser>(user, 4)(user, d);
    at<CloseUser>(user, 4)(user, d);
    bool guest = false;
    check(rt::shims::xgameruntime_user_open_handles() == base && at<GetBool>(user, 13)(user, d, &guest) != S_OK,
          "a closed handle is refused and a double close is a no-op");
    std::printf("bench xuser handles=%s dup_compare_query_close ns_per_op 1_thread=%.1f 8_threads_wall=%.1f\n",
                env_or_zero("GTA6RT_GDK_USER_HANDLES"), one, wall / (threads * per));
    at<CloseUser>(user, 4)(user, h);
}

void test_save(Query query, bool bench) {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / ("gta6rt_src_opt_" + std::to_string(GetCurrentProcessId()));
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    setenv("LEONIDA_SAVE_DIR", root.c_str(), 1);
    void* save = nullptr;
    check(query(&kSaveClass, kSaveClass, &save) == S_OK && save, "XGameSaveImpl is served");
    if (!save) return;
    Handle provider = nullptr, container = nullptr, update = nullptr;
    at<Init>(save, 3)(save, reinterpret_cast<Handle>(0x1000), "SCID", false, &provider);
    at<Create>(save, 16)(save, provider, "slots/opt", &container);
    check(provider && container, "a provider and a container");
    if (!provider || !container) return;
    std::vector<std::string> blobs = {std::string(3000, 'a'), "small", std::string(70000, 'z'), std::string(1, '\0')};
    for (size_t i = 0; i < blobs[2].size(); ++i) blobs[2][i] = static_cast<char>('a' + i * 7 % 26);
    const char* names[] = {"one", "two", "three", "four"};
    auto write_all = [&] {
        at<Create>(save, 23)(save, container, "opt", &update);
        for (int i = 0; i < 4; ++i)
            at<Write>(save, 25)(save, update, names[i], reinterpret_cast<const uint8_t*>(blobs[i].data()), blobs[i].size());
        const HRESULT hr = at<Submit>(save, 27)(save, update);
        at<Close>(save, 24)(save, update);
        return hr;
    };
    check(write_all() == S_OK, "four blobs are written");
    size_t need = 0;
    for (const auto& b : blobs) need += b.size() + sizeof(Blob) + 16;
    auto read_ok = [&](std::vector<uint64_t>& buf) {
        uint32_t count = 4;
        auto* out = reinterpret_cast<Blob*>(buf.data());
        if (at<Read>(save, 20)(save, container, names, &count, buf.size() * 8, out) != S_OK || count != 4) return false;
        for (uint32_t i = 0; i < 4; ++i)
            if (out[i].info.size != blobs[i].size() || std::memcmp(out[i].data, blobs[i].data(), blobs[i].size()) != 0)
                return false;
        return true;
    };
    std::vector<uint64_t> buf(need / 8 + 64);
    check(read_ok(buf), "the blobs read back byte for byte");
    std::atomic<uint64_t> bad{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t)
        pool.emplace_back([&] {
            std::vector<uint64_t> mine(need / 8 + 64);
            for (int i = 0; i < 300; ++i)
                if (!read_ok(mine)) bad.fetch_add(1);
        });
    for (auto& t : pool) t.join();
    check(bad.load() == 0, "4 threads reading the container 300 times each see the written bytes");
    blobs[1] = "a longer replacement for the small blob";
    blobs[2].resize(512);
    check(write_all() == S_OK && read_ok(buf), "rewritten blobs of a new size read back as written");

    const int reads = bench ? 4000 : 200;
    const auto start = Clock::now();
    uint64_t okay = 0;
    for (int i = 0; i < reads; ++i) okay += read_ok(buf);
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / reads;
    check(okay == static_cast<uint64_t>(reads), "timed reads all succeed");
    std::printf("bench gamesave fast_io=%s read_4_blobs us_per_read=%.2f\n", env_or_zero("GTA6RT_GDK_SAVE_FAST_IO"), us);
    at<Close>(save, 17)(save, container);
    at<Close>(save, 6)(save, provider);
    std::filesystem::remove_all(root, ec);
}

void test_sysinfo(bool bench) {
    using Limit = uint64_t(__stdcall*)();
    auto limit = reinterpret_cast<Limit>(rt::shims::find("xgameruntime.dll", "XSystemGetAppMemoryUsageLimit"));
    check(limit != nullptr, "XSystemGetAppMemoryUsageLimit is served");
    if (!limit) return;
    unsetenv("LEONIDA_TITLE_MEMORY_MB");
    MEMORYSTATUSEX ms{sizeof(ms)};
    GlobalMemoryStatusEx(&ms);
    check(limit() == ms.ullTotalPhys, "the limit is the physical memory");
    std::atomic<uint64_t> bad{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t)
        pool.emplace_back([&] {
            for (int i = 0; i < 2000; ++i)
                if (limit() != ms.ullTotalPhys) bad.fetch_add(1);
        });
    for (auto& t : pool) t.join();
    check(bad.load() == 0, "4 threads read the same limit");
    setenv("LEONIDA_TITLE_MEMORY_MB", "4096", 1);
    check(limit() == 4096ull << 20, "LEONIDA_TITLE_MEMORY_MB still overrides");
    unsetenv("LEONIDA_TITLE_MEMORY_MB");
    check(limit() == ms.ullTotalPhys, "and dropping it gives the physical memory again");
    const int calls = bench ? 1000000 : 20000;
    uint64_t sum = 0;
    const auto start = Clock::now();
    for (int i = 0; i < calls; ++i) sum += limit();
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / calls;
    std::printf("bench sysinfo cache=%s app_memory_limit ns_per_call=%.1f (%llu)\n", env_or_zero("GTA6RT_GDK_SYSINFO_CACHE"),
                ns, static_cast<unsigned long long>(sum & 1));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    GDK_TEST_REGISTER();
    const bool bench = argc == 2 && std::strcmp(argv[1], "bench") == 0;
    auto query = reinterpret_cast<Query>(rt::shims::find("xgameruntime.dll", "QueryApiImpl"));
    check(query != nullptr, "QueryApiImpl is registered");
    if (!query) return 1;
    test_user(query, bench);
    test_save(query, bench);
    test_sysinfo(bench);
    std::printf("%d failure(s)\n", g_failed);
    return g_failed ? 1 : 0;
}
