#include "llama-pio.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <malloc.h>

#include <atomic>
#include <string>
#include <vector>

struct llama_pio_win_file {
    HANDLE buffered   = INVALID_HANDLE_VALUE;
    HANDLE unbuffered = INVALID_HANDLE_VALUE; // INVALID when the volume refused one
    size_t alignment  = 4096;
    std::atomic<bool> nocache{false};
};

namespace {

constexpr DWORD kShare = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
// Largest single ReadFile request; aligned for every sector size. Longer requests return short
// and callers continue.
constexpr size_t kMaxRequest = size_t(1) << 30;
// Staging chunk for unaligned reads with the cache bypass on.
constexpr size_t kStagingChunk = size_t(8) << 20;

void set_errno_from_win32(DWORD err) {
    switch (err) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:     errno = ENOENT; break;
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION:  errno = EACCES; break;
        case ERROR_INVALID_HANDLE:     errno = EBADF;  break;
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY:        errno = ENOMEM; break;
        case ERROR_INVALID_PARAMETER:  errno = EINVAL; break;
        case ERROR_NOT_SUPPORTED:      errno = ENOTSUP; break;
        default:                       errno = EIO;    break;
    }
}

size_t query_alignment(HANDLE h) {
    size_t align = 512;
    FILE_STORAGE_INFO storage{};
    if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage))) {
        align = std::max<size_t>(align, storage.LogicalBytesPerSector);
        align = std::max<size_t>(align, storage.PhysicalBytesPerSectorForPerformance);
    } else {
        align = 4096;
    }
    FILE_ALIGNMENT_INFO buffer{};
    if (GetFileInformationByHandleEx(h, FileAlignmentInfo, &buffer, sizeof(buffer))) {
        align = std::max<size_t>(align, size_t(buffer.AlignmentRequirement) + 1);
    }
    // Sector sizes are powers of two; anything else means the query is not trustworthy.
    if (align & (align - 1)) {
        align = 4096;
    }
    return align;
}

llama_pio_file wrap(HANDLE buffered) {
    auto * file = new llama_pio_win_file;
    file->buffered = buffered;
    file->unbuffered = ReOpenFile(buffered, GENERIC_READ, kShare,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING);
    file->alignment = query_alignment(buffered);
    return file;
}

// Per-thread manual-reset events, one per outstanding request.
HANDLE thread_event(int i) {
    struct event_pool {
        std::vector<HANDLE> events;
        ~event_pool() { for (HANDLE e : events) CloseHandle(e); }
    };
    thread_local event_pool pool;
    while ((int) pool.events.size() <= i) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!e) {
            return nullptr;
        }
        pool.events.push_back(e);
    }
    return pool.events[(size_t) i];
}

// Issues one overlapped ReadFile per buffer, waits for all of them and returns the bytes of the
// contiguous prefix that was read.
int64_t read_requests(HANDLE h, const llama_pio_iov * iov, int niov, uint64_t offset) {
    OVERLAPPED ov[llama_pio_max_iov];
    DWORD want[llama_pio_max_iov];
    DWORD got[llama_pio_max_iov];
    DWORD err[llama_pio_max_iov];
    bool pending[llama_pio_max_iov];
    int n = 0;
    uint64_t pos = offset;
    for (int i = 0; i < niov; ++i) {
        if (iov[i].iov_len == 0) {
            continue;
        }
        const size_t len = std::min(iov[i].iov_len, kMaxRequest);
        HANDLE event = thread_event(n);
        if (!event) {
            err[n] = GetLastError();
            want[n] = (DWORD) len;
            got[n] = 0;
            pending[n] = false;
            ++n;
            break;
        }
        std::memset(&ov[n], 0, sizeof(ov[n]));
        ov[n].Offset = (DWORD) (pos & 0xffffffffu);
        ov[n].OffsetHigh = (DWORD) (pos >> 32);
        ov[n].hEvent = event;
        ResetEvent(event);
        want[n] = (DWORD) len;
        got[n] = 0;
        err[n] = ERROR_SUCCESS;
        pending[n] = true;
        if (!ReadFile(h, iov[i].iov_base, want[n], nullptr, &ov[n])) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                err[n] = e;
                pending[n] = false;
            }
        }
        ++n;
        pos += len;
        if (len < iov[i].iov_len) {
            break;
        }
    }
    // All buffers stay in use until every issued request has finished.
    for (int i = 0; i < n; ++i) {
        if (!pending[i]) {
            continue;
        }
        if (!GetOverlappedResult(h, &ov[i], &got[i], TRUE)) {
            err[i] = GetLastError();
            got[i] = 0;
        }
    }
    int64_t total = 0;
    for (int i = 0; i < n; ++i) {
        if (err[i] != ERROR_SUCCESS && err[i] != ERROR_HANDLE_EOF) {
            if (total == 0) {
                set_errno_from_win32(err[i]);
                return -1;
            }
            break;
        }
        total += got[i];
        if (got[i] < want[i]) {
            break;
        }
    }
    return total;
}

bool is_aligned(uint64_t value, size_t align) {
    return value % align == 0;
}

// Reads the aligned superset of a range into a per-thread staging buffer and copies the
// requested bytes out. Serves at most kStagingChunk bytes per call.
int64_t read_staged(const llama_pio_win_file & file, const llama_pio_iov * iov, int niov,
                    uint64_t offset, size_t total) {
    struct staging_buffer {
        void * data = nullptr;
        size_t size = 0;
        ~staging_buffer() { llama_pio_free(data); }
    };
    thread_local staging_buffer staging;

    const size_t align = file.alignment;
    const size_t want = std::min(total, kStagingChunk);
    const llama_pio_span span = llama_pio_aligned_span(offset, want, align);
    if (staging.size < span.length) {
        void * data = llama_pio_alloc(span.length, align);
        if (!data) {
            errno = ENOMEM;
            return -1;
        }
        llama_pio_free(staging.data);
        staging.data = data;
        staging.size = span.length;
    }
    llama_pio_iov one = { staging.data, span.length };
    const int64_t got = read_requests(file.unbuffered, &one, 1, span.offset);
    if (got < 0) {
        return got;
    }
    const size_t avail = (size_t) got > span.skip ? std::min(want, (size_t) got - span.skip) : 0;
    const uint8_t * src = (const uint8_t *) staging.data + span.skip;
    size_t done = 0;
    for (int i = 0; i < niov && done < avail; ++i) {
        const size_t n = std::min(iov[i].iov_len, avail - done);
        std::memcpy(iov[i].iov_base, src + done, n);
        done += n;
    }
    return (int64_t) avail;
}

} // namespace

llama_pio_file llama_pio_open(const char * path) {
    const int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
    if (wlen <= 0) {
        errno = EINVAL;
        return llama_pio_invalid;
    }
    std::wstring wpath((size_t) wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, &wpath[0], wlen);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        set_errno_from_win32(GetLastError());
        return llama_pio_invalid;
    }
    return wrap(h);
}

llama_pio_file llama_pio_dup(int fd) {
    const HANDLE source = (HANDLE) _get_osfhandle(fd);
    if (source == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return llama_pio_invalid;
    }
    HANDLE h = ReOpenFile(source, GENERIC_READ, kShare, FILE_FLAG_OVERLAPPED);
    if (h == INVALID_HANDLE_VALUE) {
        set_errno_from_win32(GetLastError());
        return llama_pio_invalid;
    }
    return wrap(h);
}

void llama_pio_close(llama_pio_file file) {
    if (!file) {
        return;
    }
    if (file->unbuffered != INVALID_HANDLE_VALUE) {
        CloseHandle(file->unbuffered);
    }
    CloseHandle(file->buffered);
    delete file;
}

int64_t llama_pio_size(llama_pio_file file) {
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file->buffered, &size)) {
        set_errno_from_win32(GetLastError());
        return -1;
    }
    return (int64_t) size.QuadPart;
}

bool llama_pio_set_nocache(llama_pio_file file, bool on) {
    if (on && file->unbuffered == INVALID_HANDLE_VALUE) {
        errno = ENOTSUP;
        return false;
    }
    file->nocache.store(on, std::memory_order_relaxed);
    return true;
}

bool llama_pio_set_readahead(llama_pio_file file, bool on) {
    // Fixed at open on Windows; unbuffered reads never read ahead.
    (void) file;
    (void) on;
    return true;
}

int64_t llama_pio_pread(llama_pio_file file, void * buf, size_t len, uint64_t offset) {
    llama_pio_iov one = { buf, len };
    return llama_pio_preadv(file, &one, 1, offset);
}

int64_t llama_pio_preadv(llama_pio_file file, const llama_pio_iov * iov, int niov, uint64_t offset) {
    if (!file || niov <= 0 || niov > llama_pio_max_iov) {
        errno = EINVAL;
        return -1;
    }
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }
    if (total == 0) {
        return 0;
    }
    if (!file->nocache.load(std::memory_order_relaxed)) {
        return read_requests(file->buffered, iov, niov, offset);
    }
    const size_t align = file->alignment;
    bool direct = is_aligned(offset, align);
    for (int i = 0; direct && i < niov; ++i) {
        direct = is_aligned((uintptr_t) iov[i].iov_base, align) && is_aligned(iov[i].iov_len, align);
    }
    if (direct) {
        return read_requests(file->unbuffered, iov, niov, offset);
    }
    return read_staged(*file, iov, niov, offset, total);
}

size_t llama_pio_alignment(llama_pio_file file) {
    return file->alignment;
}

void * llama_pio_alloc(size_t bytes, size_t align) {
    return _aligned_malloc(bytes ? bytes : 1, align);
}

void llama_pio_free(void * ptr) {
    _aligned_free(ptr);
}

#else // POSIX

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

llama_pio_file llama_pio_open(const char * path) {
    return open(path, O_RDONLY | O_CLOEXEC);
}

llama_pio_file llama_pio_dup(int fd) {
    return dup(fd);
}

void llama_pio_close(llama_pio_file file) {
    if (file >= 0) {
        close(file);
    }
}

int64_t llama_pio_size(llama_pio_file file) {
    struct stat st{};
    if (fstat(file, &st) != 0) {
        return -1;
    }
    return (int64_t) st.st_size;
}

bool llama_pio_set_nocache(llama_pio_file file, bool on) {
#ifdef __APPLE__
    return fcntl(file, F_NOCACHE, on ? 1 : 0) == 0;
#else
    (void) file;
    (void) on;
    return true;
#endif
}

bool llama_pio_set_readahead(llama_pio_file file, bool on) {
#ifdef __APPLE__
    return fcntl(file, F_RDAHEAD, on ? 1 : 0) == 0;
#else
    (void) file;
    (void) on;
    return true;
#endif
}

int64_t llama_pio_pread(llama_pio_file file, void * buf, size_t len, uint64_t offset) {
    return pread(file, buf, len, (off_t) offset);
}

int64_t llama_pio_preadv(llama_pio_file file, const llama_pio_iov * iov, int niov, uint64_t offset) {
    return preadv(file, iov, niov, (off_t) offset);
}

size_t llama_pio_alignment(llama_pio_file file) {
    (void) file;
    return 1;
}

void * llama_pio_alloc(size_t bytes, size_t align) {
    void * ptr = nullptr;
    align = std::max(align, sizeof(void *));
    if (posix_memalign(&ptr, align, bytes ? bytes : 1) != 0) {
        return nullptr;
    }
    return ptr;
}

void llama_pio_free(void * ptr) {
    std::free(ptr);
}

#endif
