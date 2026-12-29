// storage_bench: measures this machine's real speed for KV-block-sized transfers.
//   storage_bench FILE [total_mib] [threads]
// The file is created, written, read back in random block order and deleted.
// O_DIRECT is used so that the page cache does not hide the disk.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1 << 20;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Buffer {  // O_DIRECT needs page-aligned memory
    char* p;
    explicit Buffer(size_t n) : p(static_cast<char*>(std::aligned_alloc(4096, n))) {
        if (!p) throw std::bad_alloc();
        std::memset(p, 0x5a, n);
    }
    ~Buffer() { std::free(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Speed {
    double gbps, p50_ms, p99_ms;
};

// Threads take blocks from a shared counter until all are done.
Speed run(int fd, bool write, const std::vector<size_t>& order, size_t block, int threads) {
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<double> ms(order.size());
    std::vector<std::thread> pool;
    const auto t0 = Clock::now();
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            Buffer buf(block);
            for (size_t i; (i = next++) < order.size() && !failed;) {
                const auto start = Clock::now();
                for (size_t done = 0; done < block;) {
                    const auto off = static_cast<off_t>(order[i] * block + done);
                    const ssize_t n = write ? pwrite(fd, buf.p + done, block - done, off)
                                            : pread(fd, buf.p + done, block - done, off);
                    if (n <= 0) {
                        failed = true;
                        return;
                    }
                    done += static_cast<size_t>(n);
                }
                ms[i] = since(start) * 1e3;
            }
        });
    for (auto& th : pool) th.join();
    if (failed) throw std::runtime_error("I/O error");
    if (write && fsync(fd) != 0) throw std::runtime_error("fsync failed");
    const double s = since(t0);
    std::sort(ms.begin(), ms.end());
    return {static_cast<double>(order.size() * block) / s / 1e9, ms[ms.size() / 2],
            ms[ms.size() * 99 / 100]};
}

double memcpy_gbps() {
    const size_t n = 512 * MiB;
    Buffer a(n), b(n);
    const auto t0 = Clock::now();
    for (int i = 0; i < 4; ++i) {
        std::memcpy(i % 2 ? a.p : b.p, i % 2 ? b.p : a.p, n);
        asm volatile("" : : "r"(a.p), "r"(b.p) : "memory");  // keep the compiler from removing it
    }
    return 4.0 * static_cast<double>(n) / since(t0) / 1e9;
}

int main(int argc, char** argv) try {
    if (argc < 2) {
        fprintf(stderr, "usage: storage_bench FILE [total_mib=2048] [threads=4]\n");
        return 2;
    }
    const std::string path = argv[1];
    const size_t total = (argc > 2 ? std::stoul(argv[2]) : 2048) * MiB;
    const int threads = argc > 3 ? std::stoi(argv[3]) : 4;
    if (total < 16 * MiB || threads < 1) throw std::invalid_argument("need >=16 MiB and >=1 thread");

    // O_EXCL: never overwrite a file that already exists.
    const int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_DIRECT, 0600);
    if (fd < 0) throw std::runtime_error("cannot create " + path + ": " + std::strerror(errno));
    unlink(path.c_str());  // the space is freed when the program ends, even after a crash

    printf("{\"memcpy_gbps\": %.2f, \"threads\": %d, \"runs\": [", memcpy_gbps(), threads);
    const char* sep = "";
    for (size_t block : {MiB, 4 * MiB, 16 * MiB}) {
        std::vector<size_t> order(total / block);
        std::iota(order.begin(), order.end(), 0);
        const Speed w = run(fd, true, order, block, threads);
        std::shuffle(order.begin(), order.end(), std::mt19937(1));
        const Speed r = run(fd, false, order, block, threads);
        printf("%s\n  {\"block_mib\": %zu, \"write_gbps\": %.3f, \"read_gbps\": %.3f, "
               "\"read_p50_ms\": %.2f, \"read_p99_ms\": %.2f}",
               sep, block / MiB, w.gbps, r.gbps, r.p50_ms, r.p99_ms);
        sep = ",";
    }
    printf("\n]}\n");
    close(fd);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
