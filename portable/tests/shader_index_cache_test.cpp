#include "shader_library.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

using leonida::ShaderEntry;
using leonida::ShaderLibrary;

namespace {

namespace fs = std::filesystem;

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok   " : "FAIL ", what);
    if (!ok) ++g_failed;
}

struct Key {
    std::string stage;
    std::string hash;
    bool fspx;
};

std::string hex64(std::mt19937_64& rng) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 64; ++i) out += digits[rng() & 15];
    return out;
}

void write_index(const fs::path& dir, int count, unsigned seed, std::vector<Key>* keys, int variant = 0) {
    fs::create_directories(dir);
    std::mt19937_64 rng(seed);
    const char* stages[] = {"vs", "ps", "cs", "ms", "gs"};
    std::string out = "\xef\xbb\xbf{\n";
    for (int i = 0; i < count; ++i) {
        const char* stage = stages[rng() % 5];
        const bool fspx = rng() % 7 == 0;
        const std::string hash = hex64(rng);
        keys->push_back({stage, hash, fspx});
        char head[160];
        std::snprintf(head, sizeof head, "%s\"shader_%06d\": {\"stage\": \"%s\", ", i ? ",\n" : "", i, stage);
        out += head;
        if (fspx) out += "\"fspx_code_sha256\": \"" + hash + "\", \"fspx_state_sha256\": \"" + hex64(rng) + "\", ";
        else out += "\"fssm_sha256\": \"" + hash + "\", ";
        if (rng() % 3 == 0) out += "\"spv\": \"alt_" + std::to_string(i) + ".spv\", ";
        out += "\"bindings\": [" + std::string(rng() % 2 ? "1, 2, 3" : "") + "], ";
        out += "\"push_constant_bytes\": " + std::to_string((rng() % 8) * 16 + variant) + ", ";
        out += "\"local_size\": [" + std::to_string(1 + rng() % 64) + ", 1, 1], ";
        out += "\"lds_bytes\": " + std::to_string(rng() % 32768) + ", ";
        if (rng() % 2) out += std::string("\"uses_code_base\": ") + (rng() % 2 ? "true" : "false") + ", ";
        out += std::string("\"wave64\": ") + (rng() % 2 ? "true" : "false") + ", ";
        out += std::string("\"subgroup_size\": ") + (rng() % 3 ? "32" : "null") + ", ";
        if (rng() % 5 == 0) out += "\"wave64_exchange\": \"workgroup\", ";
        if (rng() % 5 == 0) out += "\"wave64_graphics\": \"B\", ";
        if (rng() % 9 == 0) out += "\"root_window\": {\"sgpr\": 16, \"dword\": 8}, ";
        out += "\"input_signature\": [{\"semantic\": \"POSITION\", \"semantic_index\": 0, \"register\": " +
               std::to_string(rng() % 8) + ", \"system_value\": 0, \"component_type\": \"float\"}], ";
        out += "\"inputs\": [0, 1, " + std::to_string(rng() % 16) + "], \"outputs\": [0], ";
        if (rng() % 6 == 0) out += "\"f16_halves\": {\"3\": [4, 5], \"7\": [8, 9]}, ";
        if (rng() % 6 == 0) out += "\"literal_samplers\": [[1, 2, 3, 4]], ";
        out += "\"max_vertices\": " + std::to_string(rng() % 256) + ", \"max_primitives\": 0, ";
        out += std::string("\"descriptor_hash\": \"") + (rng() % 2 ? "fnv1a_fmix32" : "fnv1a") + "\"}";
    }
    out += "\n}\n";
    std::ofstream(dir / "index.json", std::ios::binary) << out;
}

bool same_entry(const ShaderEntry& a, const ShaderEntry& b) {
    auto sig = [](const ShaderEntry& e) {
        std::string s;
        for (const auto& x : e.input_signature)
            s += x.semantic + "/" + std::to_string(x.semantic_index) + "/" + std::to_string(x.register_index) + "/" +
                 std::to_string(x.system_value) + "/" + x.component_type + ";";
        return s;
    };
    return a.name == b.name && a.spv_file == b.spv_file && a.stage == b.stage && a.fssm_sha256 == b.fssm_sha256 &&
           a.fspx_code_sha256 == b.fspx_code_sha256 && a.fspx_state_sha256 == b.fspx_state_sha256 &&
           a.binding_count == b.binding_count && a.push_constant_bytes == b.push_constant_bytes &&
           a.local_size == b.local_size && a.lds_bytes == b.lds_bytes && a.uses_code_base == b.uses_code_base &&
           a.code_base_known == b.code_base_known && a.wave64 == b.wave64 && a.subgroup_size == b.subgroup_size &&
           a.wave64_exchange == b.wave64_exchange && a.wave64_graphics == b.wave64_graphics &&
           a.graphics_root_window == b.graphics_root_window && sig(a) == sig(b) && a.inputs == b.inputs &&
           a.outputs == b.outputs && a.f16_halves == b.f16_halves && a.literal_samplers == b.literal_samplers &&
           a.max_vertices == b.max_vertices && a.max_primitives == b.max_primitives;
}

bool same_library(const ShaderLibrary& a, const ShaderLibrary& b, const std::vector<Key>& keys) {
    if (a.size() != b.size() || a.fspx_size() != b.fspx_size() || a.fspx_compute_size() != b.fspx_compute_size() ||
        a.fspx_gfx_size() != b.fspx_gfx_size() || a.bvh_size() != b.bvh_size() || a.exe_size() != b.exe_size() ||
        a.descriptor_hash_census().fnv1a != b.descriptor_hash_census().fnv1a ||
        a.descriptor_hash_census().fnv1a_fmix32 != b.descriptor_hash_census().fnv1a_fmix32 ||
        a.directory() != b.directory())
        return false;
    for (const Key& k : keys) {
        const auto x = k.fspx ? a.fspx_candidates(k.stage, k.hash) : a.candidates(k.stage, k.hash);
        const auto y = k.fspx ? b.fspx_candidates(k.stage, k.hash) : b.candidates(k.stage, k.hash);
        if (x.size() != y.size() || x.empty()) return false;
        for (std::size_t i = 0; i < x.size(); ++i)
            if (!same_entry(*x[i], *y[i])) return false;
    }
    return true;
}

double load_ms(bool cache, const fs::path& root, ShaderLibrary& lib) {
    if (cache) setenv("GTA6RT_HOST_SHADER_INDEX_CACHE", "1", 1);
    else unsetenv("GTA6RT_HOST_SHADER_INDEX_CACHE");
    const auto start = std::chrono::steady_clock::now();
    std::string error;
    const bool ok = lib.load(root, &error);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!ok) std::printf("load failed: %s\n", error.c_str());
    return ms;
}

void remove_caches(const fs::path& root) {
    for (const auto& item : fs::recursive_directory_iterator(root))
        if (item.path().string().find(".gta6rt-cache") != std::string::npos) fs::remove(item.path());
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = argc == 2 && std::strcmp(argv[1], "bench") == 0;
    const char* tmp = std::getenv("TMPDIR");
    const fs::path root = fs::path(tmp && *tmp ? tmp : "/tmp") / ("gta6rt_index_cache_" + std::to_string(::getpid()));
    unsetenv("GTA6RT_HOST_SHADER_INDEX_CACHE_DIR");
    std::vector<Key> keys;
    const int main_count = bench ? 26565 : 6000;
    write_index(root, main_count, 1, &keys);
    std::vector<Key> sub_keys;
    write_index(root / "fspx", 300, 2, &sub_keys);
    write_index(root / "bvh", 40, 3, &sub_keys);
    write_index(root / "exe", 200, 4, &sub_keys);
    for (Key& k : sub_keys) keys.push_back(k);

    ShaderLibrary off, cold, warm;
    const double t_off = load_ms(false, root, off);
    const double t_cold = load_ms(true, root, cold);
    const double t_warm = load_ms(true, root, warm);
    if (bench) {
        ShaderLibrary off2, warm2;
        const double t_off2 = load_ms(false, root, off2);
        const double t_warm2 = load_ms(true, root, warm2);
        std::printf("bench shader_index_load entries=%zu off_ms=%.1f/%.1f cache_cold_ms=%.1f cache_warm_ms=%.1f/%.1f\n",
                    off.size(), t_off, t_off2, t_cold, t_warm, t_warm2);
        fs::remove_all(root);
        return 0;
    }
    check(off.size() == static_cast<std::size_t>(main_count + 540), "the synthetic tree loads every entry");
    check(same_library(off, cold, keys), "the first load with the cache on equals the JSON load");
    check(fs::exists(root / "index.json.gta6rt-cache"), "the first load writes a cache beside index.json");
    check(same_library(off, warm, keys), "the load from the cache equals the JSON load");

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::vector<Key> changed;
    write_index(root, main_count, 1, &changed, 1);
    for (Key& k : sub_keys) changed.push_back(k);
    ShaderLibrary fresh_off, fresh_on;
    load_ms(false, root, fresh_off);
    load_ms(true, root, fresh_on);
    const auto* entry = fresh_on.find(changed[0].fspx ? changed[1].stage : changed[0].stage,
                                      changed[0].fspx ? changed[1].hash : changed[0].hash);
    check(entry && entry->push_constant_bytes % 16 == 1, "a rewritten index.json is read again, not served stale");
    check(same_library(fresh_off, fresh_on, changed), "after the rewrite the cached load equals the JSON load");

    {
        std::string bytes;
        leonida::ShaderIndexCache::read_file(root / "index.json.gta6rt-cache", &bytes);
        bytes[bytes.size() / 2] ^= 0x5A;
        std::ofstream(root / "index.json.gta6rt-cache", std::ios::binary | std::ios::trunc) << bytes;
        ShaderLibrary corrupt;
        load_ms(true, root, corrupt);
        check(same_library(fresh_off, corrupt, changed), "a corrupted cache is ignored and the JSON is read");
    }
    remove_caches(root);
    const fs::path elsewhere = root.string() + "_cache";
    fs::create_directories(elsewhere);
    setenv("GTA6RT_HOST_SHADER_INDEX_CACHE_DIR", elsewhere.c_str(), 1);
    fs::permissions(root, fs::perms::owner_read | fs::perms::owner_exec);
    ShaderLibrary readonly_cold, readonly_warm;
    load_ms(true, root, readonly_cold);
    load_ms(true, root, readonly_warm);
    fs::permissions(root, fs::perms::owner_all);
    check(!fs::is_empty(elsewhere) && !fs::exists(root / "index.json.gta6rt-cache"),
          "a read-only corpus caches in GTA6RT_HOST_SHADER_INDEX_CACHE_DIR");
    check(same_library(fresh_off, readonly_warm, changed), "and the load from there equals the JSON load");
    unsetenv("GTA6RT_HOST_SHADER_INDEX_CACHE_DIR");
    fs::remove_all(elsewhere);
    fs::remove_all(root);
    std::printf("%d failure(s)\n", g_failed);
    return g_failed ? 1 : 0;
}
