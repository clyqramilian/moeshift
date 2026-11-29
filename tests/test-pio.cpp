// Platform I/O layer: positioned, vectored and cache-bypass reads of a synthetic expert file.
#include "llama-pio.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); ++failures; } \
} while (0)

// Fake experts: odd sizes at odd offsets, larger than the 8 MiB staging chunk in total.
static const size_t kHeader = 777;
static const size_t kExpertBytes[] = { 4093, 1 << 20, 3 * 1000 * 1000 + 7, 513, 6 * 1024 * 1024 + 123, 8191 };
static const int kExperts = (int) (sizeof(kExpertBytes) / sizeof(kExpertBytes[0]));

static uint8_t pattern(uint64_t pos) {
    // Depends on the absolute file position, so a read from the wrong offset is detected.
    return (uint8_t) ((pos * 2654435761u) >> 13);
}

static uint64_t expert_offset(int e) {
    uint64_t off = kHeader;
    for (int i = 0; i < e; ++i) {
        off += kExpertBytes[i];
    }
    return off;
}

static bool matches(const uint8_t * data, size_t n, uint64_t pos) {
    for (size_t i = 0; i < n; ++i) {
        if (data[i] != pattern(pos + i)) {
            std::fprintf(stderr, "mismatch at file offset %llu\n", (unsigned long long) (pos + i));
            return false;
        }
    }
    return true;
}

// Same loop the streaming code uses: retry EINTR, advance on short reads, stop at EOF.
static size_t readv_all(llama_pio_file f, const llama_pio_iov * iov, int niov, uint64_t offset) {
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }
    size_t done = 0;
    while (done < total) {
        llama_pio_iov cur[llama_pio_max_iov];
        int cn = 0;
        size_t skip = done;
        for (int i = 0; i < niov; ++i) {
            if (skip >= iov[i].iov_len) {
                skip -= iov[i].iov_len;
                continue;
            }
            cur[cn].iov_base = (uint8_t *) iov[i].iov_base + skip;
            cur[cn].iov_len = iov[i].iov_len - skip;
            skip = 0;
            ++cn;
        }
        const int64_t n = llama_pio_preadv(f, cur, cn, offset + done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        done += (size_t) n;
    }
    return done;
}

static void check_reads(llama_pio_file f, uint64_t file_size, const char * mode) {
    std::fprintf(stderr, "  %s\n", mode);
    // Positioned read of every expert.
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> buf(kExpertBytes[e]);
        llama_pio_iov one = { buf.data(), buf.size() };
        CHECK(readv_all(f, &one, 1, expert_offset(e)) == buf.size());
        CHECK(matches(buf.data(), buf.size(), expert_offset(e)));
    }
    // Single llama_pio_pread at an odd offset.
    {
        uint8_t buf[100];
        const int64_t n = llama_pio_pread(f, buf, sizeof(buf), 12345);
        CHECK(n > 0 && n <= (int64_t) sizeof(buf));
        CHECK(n > 0 && matches(buf, (size_t) n, 12345));
    }
    // Vectored read of experts 1..4 in one span, each into its own buffer (slot layout), with
    // the buffers at odd addresses inside one allocation.
    {
        std::vector<uint8_t> arena(1 + kExpertBytes[1] + 3 + kExpertBytes[2] + 5 + kExpertBytes[3] + 1 + kExpertBytes[4]);
        llama_pio_iov iov[4];
        size_t at = 1;
        for (int e = 1; e <= 4; ++e) {
            iov[e - 1] = { arena.data() + at, kExpertBytes[e] };
            at += kExpertBytes[e] + (e == 1 ? 3 : e == 2 ? 5 : 1);
        }
        const size_t want = kExpertBytes[1] + kExpertBytes[2] + kExpertBytes[3] + kExpertBytes[4];
        CHECK(readv_all(f, iov, 4, expert_offset(1)) == want);
        for (int e = 1; e <= 4; ++e) {
            CHECK(matches((const uint8_t *) iov[e - 1].iov_base, kExpertBytes[e], expert_offset(e)));
        }
    }
    // Short read at EOF: ask for 1000 bytes past the end of the last expert.
    {
        const uint64_t off = expert_offset(kExperts - 1) + 17;
        std::vector<uint8_t> buf(kExpertBytes[kExperts - 1] + 1000);
        llama_pio_iov one = { buf.data(), buf.size() };
        const size_t got = readv_all(f, &one, 1, off);
        CHECK(got == file_size - off);
        CHECK(matches(buf.data(), got, off));
        const int64_t n = llama_pio_pread(f, buf.data(), 10, file_size);
        CHECK(n == 0);
        const int64_t m = llama_pio_pread(f, buf.data(), 10, file_size + 4096);
        CHECK(m == 0);
    }
    // Aligned superset read into an aligned buffer: the zero-copy path for upload buffers.
    {
        const size_t align = std::max<size_t>(llama_pio_alignment(f), 4096);
        const llama_pio_span span = llama_pio_aligned_span(expert_offset(2), kExpertBytes[2], align);
        CHECK(span.offset % align == 0 && span.length % align == 0);
        CHECK(span.skip == expert_offset(2) - span.offset);
        CHECK(span.offset + span.length >= expert_offset(2) + kExpertBytes[2]);
        auto * buf = (uint8_t *) llama_pio_alloc(span.length, align);
        CHECK(buf && (uintptr_t) buf % align == 0);
        llama_pio_iov one = { buf, span.length };
        CHECK(readv_all(f, &one, 1, span.offset) == span.length);
        CHECK(matches(buf + span.skip, kExpertBytes[2], expert_offset(2)));
        llama_pio_free(buf);
    }
    // Concurrent readers on one handle (the I/O worker threads share it).
    {
        std::vector<int> ok(4, 0);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]() {
                bool good = true;
                for (int r = 0; r < 20; ++r) {
                    const int e = (t + r) % kExperts;
                    std::vector<uint8_t> buf(kExpertBytes[e]);
                    llama_pio_iov one = { buf.data(), buf.size() };
                    good = good && readv_all(f, &one, 1, expert_offset(e)) == buf.size() &&
                           matches(buf.data(), buf.size(), expert_offset(e));
                }
                ok[(size_t) t] = good;
            });
        }
        for (auto & th : threads) {
            th.join();
        }
        for (int v : ok) {
            CHECK(v == 1);
        }
    }
}

int main() {
    const std::string path = "pio-test-experts.bin";
    uint64_t file_size = expert_offset(kExperts);
    {
        std::FILE * fp = std::fopen(path.c_str(), "wb");
        CHECK(fp != nullptr);
        if (!fp) {
            return 1;
        }
        std::vector<uint8_t> data(file_size);
        for (uint64_t i = 0; i < file_size; ++i) {
            data[i] = pattern(i);
        }
        CHECK(std::fwrite(data.data(), 1, data.size(), fp) == data.size());
        std::fclose(fp);
    }

    CHECK(llama_pio_open("pio-test-does-not-exist.bin") == llama_pio_invalid && errno == ENOENT);

    llama_pio_file f = llama_pio_open(path.c_str());
    CHECK(f != llama_pio_invalid);
    if (f == llama_pio_invalid) {
        return 1;
    }
    CHECK(llama_pio_size(f) == (int64_t) file_size);
    const size_t align = llama_pio_alignment(f);
    CHECK(align >= 1 && (align & (align - 1)) == 0);
    std::fprintf(stderr, "alignment=%zu size=%llu\n", align, (unsigned long long) file_size);

    check_reads(f, file_size, "buffered");
    const bool nocache = llama_pio_set_nocache(f, true);
    CHECK(nocache);
    if (nocache) {
        check_reads(f, file_size, "cache bypass");
    }
    CHECK(llama_pio_set_readahead(f, false));
    CHECK(llama_pio_set_nocache(f, false));
    check_reads(f, file_size, "buffered again");
    llama_pio_close(f);

    // Independent handle from a CRT/POSIX descriptor, as llama_file::file_id() provides.
#ifdef _WIN32
    const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    const int fd = open(path.c_str(), O_RDONLY);
#endif
    CHECK(fd >= 0);
    llama_pio_file d = llama_pio_dup(fd);
#ifdef _WIN32
    _close(fd);
#else
    close(fd);
#endif
    CHECK(d != llama_pio_invalid);
    if (d != llama_pio_invalid) {
        CHECK(llama_pio_size(d) == (int64_t) file_size);
        CHECK(llama_pio_set_nocache(d, true));
        check_reads(d, file_size, "dup + cache bypass");
        llama_pio_close(d);
    }

    std::remove(path.c_str());
    if (failures) {
        std::fprintf(stderr, "test-pio: %d failure(s)\n", failures);
        return 1;
    }
    std::fprintf(stderr, "test-pio: OK\n");
    return 0;
}
