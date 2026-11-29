#pragma once

// Platform I/O for SSD expert streaming: positioned and vectored reads with an optional
// filesystem-cache bypass.
//
// Read results follow pread(2): > 0 is the number of bytes read (it may be short), 0 is end of
// file, -1 is an error with errno set. On POSIX, EINTR can occur and callers retry; callers loop
// until a request is complete.
//
//   macOS    open(O_RDONLY | O_CLOEXEC), pread, preadv, fcntl(F_NOCACHE), fcntl(F_RDAHEAD).
//            These are the same calls the streaming path made before this layer existed.
//   Linux    open, pread, preadv. The cache bypass and read-ahead switches are accepted and
//            do nothing (no O_DIRECT).
//   Windows  Two handles per file: a buffered one and an unbuffered one
//            (FILE_FLAG_NO_BUFFERING), both FILE_FLAG_OVERLAPPED so threads can read the same
//            file concurrently. The vectored read issues one overlapped ReadFile per buffer and
//            waits for all of them. With the cache bypass on, unbuffered reads need the file
//            offset, every buffer address and every length aligned to llama_pio_alignment().
//            Requests that already satisfy this go straight into the caller's buffers.
//            Others are served by reading the aligned superset of the range into a per-thread
//            staging buffer and copying the sub-range out. That costs a memcpy per read. A
//            caller that wants no copy (a pinned upload buffer, for example) uses
//            llama_pio_aligned_span(), reads span.length bytes at span.offset into a buffer
//            from llama_pio_alloc(), and uses the bytes starting at span.skip.

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
struct llama_pio_iov {
    void * iov_base;
    size_t iov_len;
};
struct llama_pio_win_file;
using llama_pio_file = llama_pio_win_file *;
constexpr llama_pio_file llama_pio_invalid = nullptr;
#else
#include <sys/uio.h>
using llama_pio_iov = struct iovec;
using llama_pio_file = int;
constexpr llama_pio_file llama_pio_invalid = -1;
#endif

// Maximum buffers in one llama_pio_preadv call.
constexpr int llama_pio_max_iov = 64;

// Opens a file read-only. The path is UTF-8. Returns llama_pio_invalid and sets errno on failure.
llama_pio_file llama_pio_open(const char * path);

// Opens an independent read handle for an fd from llama_file::file_id() (a CRT descriptor on
// Windows). Returns llama_pio_invalid and sets errno on failure.
llama_pio_file llama_pio_dup(int fd);

void llama_pio_close(llama_pio_file file);

// File size in bytes, or -1 with errno set.
int64_t llama_pio_size(llama_pio_file file);

// Turns the filesystem-cache bypass on or off. Data is unaffected. Returns false with errno set
// when the switch failed; reads then keep the previous mode.
bool llama_pio_set_nocache(llama_pio_file file, bool on);

// Turns read-ahead on or off where the platform can change it on an open file (macOS).
bool llama_pio_set_readahead(llama_pio_file file, bool on);

int64_t llama_pio_pread(llama_pio_file file, void * buf, size_t len, uint64_t offset);

// Reads one contiguous file range into niov buffers (1 <= niov <= llama_pio_max_iov).
int64_t llama_pio_preadv(llama_pio_file file, const llama_pio_iov * iov, int niov, uint64_t offset);

// Alignment that offsets, lengths and buffer addresses need for reads to go straight into the
// caller's buffers with the cache bypass on. 1 when there is no such requirement (POSIX).
size_t llama_pio_alignment(llama_pio_file file);

inline uint64_t llama_pio_align_down(uint64_t value, size_t align) {
    return value / align * align;
}

inline uint64_t llama_pio_align_up(uint64_t value, size_t align) {
    return (value + align - 1) / align * align;
}

// Aligned superset of [offset, offset + length): read `length` bytes at `offset`, the requested
// bytes start at `skip`.
struct llama_pio_span {
    uint64_t offset;
    size_t   length;
    size_t   skip;
};

inline llama_pio_span llama_pio_aligned_span(uint64_t offset, size_t length, size_t align) {
    const uint64_t begin = llama_pio_align_down(offset, align);
    const uint64_t end   = llama_pio_align_up(offset + length, align);
    return { begin, (size_t) (end - begin), (size_t) (offset - begin) };
}

// Aligned host allocation (align is a power of two). Returns nullptr on failure.
void * llama_pio_alloc(size_t bytes, size_t align);
void   llama_pio_free(void * ptr);
