// Standalone UMA-S l<=2 FP32 Wigner gather + radial + M-major packing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef XEUMA_ESIMD
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#define DEVICE SYCL_ESIMD_FUNCTION ESIMD_INLINE
#else
#define DEVICE inline
#endif

constexpr int C = 128;
constexpr int pair_width = 2 * C;

template <class V> DEVICE V load(const float* p) {
    if constexpr (std::is_same_v<V, float>)
        return *p;
    else
        return V(p);
}

template <int L, class V>
DEVICE void rotate(int edge, int lane, int edges, const float* x, const float* w,
                   const float* radial, float* packed) {
    constexpr int width = 2 * L + 1;
    constexpr int offset = L == 0 ? 0 : L == 1 ? 1 : 10;
    constexpr int l_to_m[] = {0, 5, 1, 3, 8, 6, 2, 4, 7};
    V rows[width];
#ifdef XEUMA_ESIMD
#pragma unroll
#endif
    for (int j = 0; j < width; ++j)
        rows[j] = load<V>(x + (L * L + j) * C);
#ifdef XEUMA_ESIMD
#pragma unroll
#endif
    for (int i = 0; i < width; ++i) {
        V value = rows[0] * w[offset + i * width];
#ifdef XEUMA_ESIMD
#pragma unroll
#endif
        for (int j = 1; j < width; ++j)
            value += rows[j] * w[offset + i * width + j];
        const int m = l_to_m[L * L + i];
        const int slot = m < 3 ? m : m < 7 ? 3 + (m - 3) % 2 : 5;
        const int dest = m < 3   ? edge * 3 + m
                         : m < 7 ? edges * 3 + edge * 4 + m - 3
                                 : edges * 7 + edge * 2 + m - 7;
        value *= load<V>(radial + slot * pair_width + lane);
        float* out = packed + dest * pair_width + lane;
        if constexpr (std::is_same_v<V, float>)
            *out = value;
        else
            value.copy_to(out);
    }
}

template <class V>
DEVICE void produce(int edge, int lane, int edges, const float* x, const int64_t* index,
                    const float* w, const float* radial, float* packed) {
    x += index[(lane / C) * edges + edge] * (9 * C) + lane % C;
    w += edge * 35;
    radial += edge * 12 * C;
    rotate<0, V>(edge, lane, edges, x, w, radial, packed);
    rotate<1, V>(edge, lane, edges, x, w, radial, packed);
    rotate<2, V>(edge, lane, edges, x, w, radial, packed);
}

#ifdef XEUMA_ESIMD
// All inputs are allocated and copied once, outside the timing window.
template <class T> struct DeviceArray {
    sycl::queue& queue;
    T* data;
    DeviceArray(sycl::queue& q, const std::vector<T>& host)
        : queue(q), data(sycl::malloc_device<T>(host.size(), q)) {
        if (!data)
            throw std::bad_alloc();
        try {
            q.copy(host.data(), data, host.size()).wait_and_throw();
        } catch (...) {
            sycl::free(data, queue);
            throw;
        }
    }
    DeviceArray(const DeviceArray&) = delete;
    ~DeviceArray() { sycl::free(data, queue); }
};

void benchmark(int edges, const std::vector<float>& x, const std::vector<int64_t>& index,
               const std::vector<float>& w, const std::vector<float>& radial,
               const std::vector<float>& reference) {
    auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devices.size() != 1 || devices[0].get_backend() != sycl::backend::ext_oneapi_level_zero ||
        devices[0].get_info<sycl::info::device::name>().find("B70") == std::string::npos)
        throw std::runtime_error("Isolate exactly one idle Level Zero B70 first");
    sycl::queue q(devices[0], sycl::property::queue::enable_profiling{});
    DeviceArray dx(q, x), dw(q, w), dr(q, radial);
    DeviceArray di(q, index);
    std::vector<float> actual(reference.size(), NAN);
    DeviceArray dy(q, actual);
    std::vector<double> ms;
    for (int i = 0; i < 30; ++i) {
        auto event =
            q.parallel_for(sycl::range<1>(edges * (pair_width / 32)),
                           [=, a = dx.data, b = di.data, c = dw.data, d = dr.data,
                            y = dy.data](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                               using Vec = sycl::ext::intel::esimd::simd<float, 32>;
                               const int tid = id[0];
                               produce<Vec>(tid / (pair_width / 32), tid % (pair_width / 32) * 32,
                                            edges, a, b, c, d, y);
                           });
        event.wait_and_throw();
        using namespace sycl::info::event_profiling;
        if (i >= 4)
            ms.push_back((event.get_profiling_info<command_end>() -
                          event.get_profiling_info<command_start>()) *
                         1e-6);
    }
    q.copy(dy.data, actual.data(), actual.size()).wait_and_throw();
    float max_error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        float error = std::abs(actual[i] - reference[i]);
        if (!(error <= 2e-5f))
            throw std::runtime_error("ESIMD output differs from CPU");
        max_error = std::max(max_error, error);
    }
    std::sort(ms.begin(), ms.end());
    std::cout << "synthetic_edges=" << edges << " C=" << C << " max_abs=" << max_error
              << " kernel_median_ms=" << (ms[12] + ms[13]) / 2 << " kernel_p95_ms=" << ms[24]
              << '\n';
}
#endif

int main(int argc, char** argv) try {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    const bool oracle = mode == "--oracle";
    if (!oracle && mode != "--gpu")
        throw std::runtime_error("Pass --oracle or --gpu");
#ifndef XEUMA_ESIMD
    if (!oracle)
        throw std::runtime_error("Rebuild with ESIMD for --gpu");
#endif
    const int nodes = oracle ? 7 : 712;
    const int edges = oracle ? 11 : 28868;
    std::vector<int64_t> index(2 * edges);
    std::vector<float> x(nodes * 9 * C), w(edges * 35), radial(edges * 12 * C);
    std::vector<float> packed(edges * 18 * C, NAN);
    uint32_t state = 7104;
    auto next = [&]() { return state = state * 1664525u + 1013904223u; };
    for (auto& i : index)
        i = next() % nodes;
    for (auto* vec : {&x, &w, &radial})
        for (auto& value : *vec)
            value = float(int(next() >> 16) - 32768) / 32768.f;
    for (int e = 0; e < edges; ++e)
        for (int lane = 0; lane < pair_width; ++lane)
            produce<float>(e, lane, edges, x.data(), index.data(), w.data(), radial.data(),
                           packed.data());
    if (oracle) {
        auto write = [](const auto& vec) {
            std::cout.write(reinterpret_cast<const char*>(vec.data()), vec.size() * sizeof(vec[0]));
        };
        write(index);
        write(x);
        write(w);
        write(radial);
        write(packed);
    }
#ifdef XEUMA_ESIMD
    else
        benchmark(edges, x, index, w, radial, packed);
#endif
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
