/* SPDX-License-Identifier: Apache-2.0
 *
 * _slab_io.c
 * Zero-GIL O_DIRECT NVMe KV-Cache Slab & 4KiB-Aligned Pinned Staging Pool
 * for vLLM 0.35.0 + spark_ds41 on NVIDIA DGX Spark (GB10 sm_121, ARM64).
 */
#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cuda_runtime_api.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define BLOCK_ALIGN 4096ULL
#define SUPER_MAGIC 0x53504B56534C4142ULL /* "SPKVSLAB" */
#define SUPER_VERSION 1U
#define SLOT_MAGIC 0x53504B56U            /* "SPKV" */
#define MAX_STAGING_SLOTS 64

enum {
    SLAB_OK = 0,
    SLAB_ERR_ARGS = -1,
    SLAB_ERR_IO = -2,
    SLAB_ERR_CUDA = -3,
    SLAB_ERR_MAGIC = -4,
    SLAB_ERR_FRAME_ID = -5,
    SLAB_ERR_GEN_MISMATCH = -6,
    SLAB_ERR_KEY_MISMATCH = -7,
    SLAB_ERR_CODEC_MISMATCH = -8,
    SLAB_ERR_BOUNDS = -9,
    SLAB_ERR_DIGEST_MISMATCH = -10,
    SLAB_ERR_CLOSED = -11
};

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t default_codec;
    uint64_t raw_page_bytes;
    uint64_t slot_stride;
    uint64_t num_frames;
    uint64_t header_digest;
    uint8_t  reserved[4048];
} slab_superblock_t;

_Static_assert(sizeof(slab_superblock_t) == 4096, "Superblock must be 4096 bytes");

typedef struct __attribute__((packed)) {
    uint32_t magic;          /* SLOT_MAGIC (0x53504B56) */
    uint8_t  codec;          /* 0 = RAW */
    uint8_t  resource_class; /* KV group index */
    uint16_t flags;          /* Reserved flags (0) */
    uint32_t frame_id;       /* 0 .. num_frames - 1 */
    uint32_t reserved0;      /* 0 */
    uint64_t generation;     /* Monotonic frame generation */
    uint32_t raw_bytes;      /* Uncompressed page size */
    uint32_t payload_bytes;  /* Encoded payload size */
    uint64_t key_digest;     /* XxHash64(OffloadKey) */
    uint64_t payload_digest; /* XxHash64(payload[0..payload_bytes]) */
    uint8_t  reserved1[16];  /* Zeroed */
} slot_header_t;

_Static_assert(sizeof(slot_header_t) == 64, "SlotHeader must be 64 bytes");

/* Canonical XXH64 implementation (seed = 0) */
static const uint64_t XXH_PRIME64_1 = 0x9E3779B185EBCA87ULL;
static const uint64_t XXH_PRIME64_2 = 0xC2B2AE3D27D4EB4FULL;
static const uint64_t XXH_PRIME64_3 = 0x165667B19E3779F9ULL;
static const uint64_t XXH_PRIME64_4 = 0x85EBCA77C2B2AE63ULL;
static const uint64_t XXH_PRIME64_5 = 0x27D4EB2F165667C5ULL;

static inline uint64_t xxh_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t xxh_read64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t xxh_read32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t xxh64_round(uint64_t acc, uint64_t input) {
    acc += input * XXH_PRIME64_2;
    acc = xxh_rotl64(acc, 31);
    acc *= XXH_PRIME64_1;
    return acc;
}

static inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) {
    val = xxh64_round(0, val);
    acc ^= val;
    acc = acc * XXH_PRIME64_1 + XXH_PRIME64_4;
    return acc;
}

static uint64_t xxh64_hash(const void *input, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)input;
    const uint8_t *const end = p + len;
    uint64_t h64;

    if (len >= 32) {
        const uint8_t *const limit = end - 32;
        uint64_t v1 = seed + XXH_PRIME64_1 + XXH_PRIME64_2;
        uint64_t v2 = seed + XXH_PRIME64_2;
        uint64_t v3 = seed + 0;
        uint64_t v4 = seed - XXH_PRIME64_1;
        do {
            v1 = xxh64_round(v1, xxh_read64(p));      p += 8;
            v2 = xxh64_round(v2, xxh_read64(p));      p += 8;
            v3 = xxh64_round(v3, xxh_read64(p));      p += 8;
            v4 = xxh64_round(v4, xxh_read64(p));      p += 8;
        } while (p <= limit);

        h64 = xxh_rotl64(v1, 1) + xxh_rotl64(v2, 7) +
              xxh_rotl64(v3, 12) + xxh_rotl64(v4, 18);
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + XXH_PRIME64_5;
    }

    h64 += (uint64_t)len;

    while (p + 8 <= end) {
        uint64_t k1 = xxh64_round(0, xxh_read64(p));
        h64 ^= k1;
        h64 = xxh_rotl64(h64, 27) * XXH_PRIME64_1 + XXH_PRIME64_4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= (uint64_t)xxh_read32(p) * XXH_PRIME64_1;
        h64 = xxh_rotl64(h64, 23) * XXH_PRIME64_2 + XXH_PRIME64_3;
        p += 4;
    }
    while (p < end) {
        h64 ^= (uint64_t)(*p) * XXH_PRIME64_5;
        h64 = xxh_rotl64(h64, 11) * XXH_PRIME64_1;
        p++;
    }

    h64 ^= h64 >> 33;
    h64 *= XXH_PRIME64_2;
    h64 ^= h64 >> 29;
    h64 *= XXH_PRIME64_3;
    h64 ^= h64 >> 32;
    return h64;
}

static inline size_t align_up_4k(size_t n) {
    return (n + (BLOCK_ALIGN - 1ULL)) & ~(BLOCK_ALIGN - 1ULL);
}

typedef struct {
    int fd;
    bool closed;
    bool use_o_direct;
    bool cuda_registered;
    size_t raw_page_bytes;
    size_t slot_stride;
    uint32_t num_frames;
    int num_staging_slots;
    uint8_t *staging_base;
    size_t staging_total_bytes;

    pthread_mutex_t lock;
    pthread_cond_t cond;
    uint64_t free_mask;

    /* Telemetry counters */
    uint64_t writes_ok;
    uint64_t reads_ok;
    uint64_t bytes_written;
    uint64_t bytes_read;
    uint64_t io_errors;
    uint64_t digest_errors;
    uint64_t gen_errors;
} nvme_slab_t;

static int aligned_pwrite_all(int fd, const uint8_t *buf, size_t len, off_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t n;
        do {
            n = pwrite(fd, buf + done, len - done, offset + (off_t)done);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) {
            return SLAB_ERR_IO;
        }
        done += (size_t)n;
    }
    return SLAB_OK;
}

static int aligned_pread_all(int fd, uint8_t *buf, size_t len, off_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t n;
        do {
            n = pread(fd, buf + done, len - done, offset + (off_t)done);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) {
            return SLAB_ERR_IO;
        }
        done += (size_t)n;
    }
    return SLAB_OK;
}

static int checkout_slots(nvme_slab_t *slab, int want, int *out_indices) {
    int got = 0;
    pthread_mutex_lock(&slab->lock);
    while (!slab->closed && slab->free_mask == 0ULL) {
        pthread_cond_wait(&slab->cond, &slab->lock);
    }
    if (slab->closed) {
        pthread_mutex_unlock(&slab->lock);
        return -1;
    }
    while (got < want && slab->free_mask != 0ULL) {
        int bit = __builtin_ctzll(slab->free_mask);
        slab->free_mask &= ~(1ULL << bit);
        out_indices[got++] = bit;
    }
    pthread_mutex_unlock(&slab->lock);
    return got;
}

static void release_slots(nvme_slab_t *slab, const int *indices, int count) {
    if (count <= 0) return;
    pthread_mutex_lock(&slab->lock);
    for (int i = 0; i < count; i++) {
        slab->free_mask |= (1ULL << indices[i]);
    }
    pthread_cond_broadcast(&slab->cond);
    pthread_mutex_unlock(&slab->lock);
}

static void slab_close_internal(nvme_slab_t *slab) {
    if (!slab) return;
    pthread_mutex_lock(&slab->lock);
    if (slab->closed) {
        pthread_mutex_unlock(&slab->lock);
        return;
    }
    slab->closed = true;
    pthread_cond_broadcast(&slab->cond);
    pthread_mutex_unlock(&slab->lock);

    if (slab->fd >= 0) {
        close(slab->fd);
        slab->fd = -1;
    }
    if (slab->staging_base) {
        if (slab->cuda_registered) {
            cudaHostUnregister(slab->staging_base);
            slab->cuda_registered = false;
        }
        free(slab->staging_base);
        slab->staging_base = NULL;
    }
}

static void slab_capsule_destructor(PyObject *capsule) {
    nvme_slab_t *slab = (nvme_slab_t *)PyCapsule_GetPointer(capsule, "nvme_slab_t");
    if (!slab) return;
    slab_close_internal(slab);
    pthread_cond_destroy(&slab->cond);
    pthread_mutex_destroy(&slab->lock);
    free(slab);
}

static nvme_slab_t *get_slab(PyObject *capsule) {
    nvme_slab_t *slab = (nvme_slab_t *)PyCapsule_GetPointer(capsule, "nvme_slab_t");
    if (!slab) return NULL;
    if (slab->closed) {
        PyErr_SetString(PyExc_RuntimeError, "NVMe slab is closed");
        return NULL;
    }
    return slab;
}

static PyObject *py_xxh64(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer view;
    unsigned long long seed = 0ULL;
    if (!PyArg_ParseTuple(args, "y*|K", &view, &seed)) {
        return NULL;
    }
    uint64_t digest = xxh64_hash(view.buf, (size_t)view.len, (uint64_t)seed);
    PyBuffer_Release(&view);
    return PyLong_FromUnsignedLongLong((unsigned long long)digest);
}

static PyObject *py_open_slab(PyObject *self, PyObject *args, PyObject *kwds) {
    (void)self;
    static char *kwlist[] = {
        "path", "raw_page_bytes", "max_encoded_bytes", "total_bytes",
        "num_staging_slots", "default_codec", "register_cuda", "require_o_direct",
        NULL
    };
    const char *path = NULL;
    unsigned long long raw_page_bytes_ull = 0;
    unsigned long long max_encoded_bytes_ull = 0;
    unsigned long long total_bytes_ull = 0;
    int num_staging_slots = 32;
    unsigned int default_codec = 0;
    int register_cuda = 1;
    int require_o_direct = 1;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "sKKK|iIpp", kwlist,
            &path, &raw_page_bytes_ull, &max_encoded_bytes_ull, &total_bytes_ull,
            &num_staging_slots, &default_codec, &register_cuda, &require_o_direct)) {
        return NULL;
    }

    if (raw_page_bytes_ull == 0 || max_encoded_bytes_ull == 0) {
        PyErr_SetString(PyExc_ValueError, "raw_page_bytes and max_encoded_bytes must be > 0");
        return NULL;
    }
    if (num_staging_slots < 2 || num_staging_slots > MAX_STAGING_SLOTS) {
        PyErr_SetString(PyExc_ValueError, "num_staging_slots must be between 2 and 64");
        return NULL;
    }

    size_t slot_stride = align_up_4k(sizeof(slot_header_t) + (size_t)max_encoded_bytes_ull);
    if (total_bytes_ull < 2ULL * slot_stride) {
        PyErr_Format(PyExc_ValueError,
                     "total_bytes (%llu) must hold at least superblock + 1 frame (%zu)",
                     total_bytes_ull, 2 * slot_stride);
        return NULL;
    }
    uint64_t num_frames_u64 = (total_bytes_ull / slot_stride) - 1ULL;
    if (num_frames_u64 == 0 || num_frames_u64 > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "num_frames out of valid uint32 range");
        return NULL;
    }
    size_t file_bytes = (size_t)(num_frames_u64 + 1ULL) * slot_stride;
    size_t staging_total = (size_t)num_staging_slots * slot_stride;
    if (staging_total > (64ULL << 20)) {
        PyErr_Format(PyExc_ValueError,
                     "Staging buffer (%zu bytes) exceeds 64 MiB GB10 cap; reduce num_staging_slots",
                     staging_total);
        return NULL;
    }

    int flags = O_RDWR | O_CREAT | O_DIRECT;
    bool used_direct = true;
    int fd = open(path, flags, 0600);
    if (fd < 0 && errno == EINVAL) {
        if (require_o_direct) {
            PyErr_Format(PyExc_OSError,
                         "O_DIRECT open failed with EINVAL on '%s' (likely tmpfs or Docker OverlayFS; "
                         "KV_SLAB_DIR must reside on a host-mounted ext4/XFS NVMe volume)",
                         path);
            return NULL;
        }
        fd = open(path, O_RDWR | O_CREAT, 0600);
        used_direct = false;
    }
    if (fd < 0) {
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    }

    int falloc_rc;
    Py_BEGIN_ALLOW_THREADS
    falloc_rc = fallocate(fd, 0, 0, (off_t)file_bytes);
    if (falloc_rc != 0) {
        if (ftruncate(fd, (off_t)file_bytes) == 0) {
            falloc_rc = 0;
        }
    }
    Py_END_ALLOW_THREADS
    if (falloc_rc != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    }

    void *staging_mem = NULL;
    int align_rc = posix_memalign(&staging_mem, BLOCK_ALIGN, staging_total);
    if (align_rc != 0 || !staging_mem) {
        close(fd);
        PyErr_NoMemory();
        return NULL;
    }
    memset(staging_mem, 0, slot_stride);

    /* Write and fsync superblock at slot 0 using aligned staging slot 0 */
    slab_superblock_t *sb = (slab_superblock_t *)staging_mem;
    sb->magic = SUPER_MAGIC;
    sb->version = SUPER_VERSION;
    sb->default_codec = default_codec;
    sb->raw_page_bytes = (uint64_t)raw_page_bytes_ull;
    sb->slot_stride = (uint64_t)slot_stride;
    sb->num_frames = num_frames_u64;
    sb->header_digest = xxh64_hash(sb, offsetof(slab_superblock_t, header_digest), 0);

    int sb_rc = aligned_pwrite_all(fd, (const uint8_t *)staging_mem, slot_stride, 0);
    if (sb_rc != SLAB_OK || fsync(fd) != 0) {
        int saved = errno ? errno : EIO;
        free(staging_mem);
        close(fd);
        errno = saved;
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    }

    bool cuda_reg = false;
    if (register_cuda) {
        cudaError_t cerr = cudaHostRegister(staging_mem, staging_total, cudaHostRegisterDefault);
        if (cerr != cudaSuccess) {
            free(staging_mem);
            close(fd);
            PyErr_Format(PyExc_RuntimeError, "cudaHostRegister(%zu bytes) failed: %s",
                         staging_total, cudaGetErrorString(cerr));
            return NULL;
        }
        cuda_reg = true;
    }

    nvme_slab_t *slab = (nvme_slab_t *)calloc(1, sizeof(nvme_slab_t));
    if (!slab) {
        if (cuda_reg) cudaHostUnregister(staging_mem);
        free(staging_mem);
        close(fd);
        return PyErr_NoMemory();
    }

    slab->fd = fd;
    slab->closed = false;
    slab->use_o_direct = used_direct;
    slab->cuda_registered = cuda_reg;
    slab->raw_page_bytes = (size_t)raw_page_bytes_ull;
    slab->slot_stride = slot_stride;
    slab->num_frames = (uint32_t)num_frames_u64;
    slab->num_staging_slots = num_staging_slots;
    slab->staging_base = (uint8_t *)staging_mem;
    slab->staging_total_bytes = staging_total;
    pthread_mutex_init(&slab->lock, NULL);
    pthread_cond_init(&slab->cond, NULL);
    slab->free_mask = (num_staging_slots == 64) ? ~0ULL : ((1ULL << num_staging_slots) - 1ULL);

    PyObject *cap = PyCapsule_New(slab, "nvme_slab_t", slab_capsule_destructor);
    if (!cap) {
        slab_close_internal(slab);
        pthread_cond_destroy(&slab->cond);
        pthread_mutex_destroy(&slab->lock);
        free(slab);
        return NULL;
    }
    return cap;
}

static PyObject *py_close_slab(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    nvme_slab_t *slab = (nvme_slab_t *)PyCapsule_GetPointer(cap, "nvme_slab_t");
    if (!slab) return NULL;
    slab_close_internal(slab);
    Py_RETURN_NONE;
}

static PyObject *py_slab_info(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    nvme_slab_t *slab = (nvme_slab_t *)PyCapsule_GetPointer(cap, "nvme_slab_t");
    if (!slab) return NULL;

    uint64_t writes_ok, reads_ok, bytes_w, bytes_r, io_err, dig_err, gen_err;
    pthread_mutex_lock(&slab->lock);
    writes_ok = slab->writes_ok;
    reads_ok = slab->reads_ok;
    bytes_w = slab->bytes_written;
    bytes_r = slab->bytes_read;
    io_err = slab->io_errors;
    dig_err = slab->digest_errors;
    gen_err = slab->gen_errors;
    pthread_mutex_unlock(&slab->lock);

    return Py_BuildValue(
        "{s:K,s:K,s:I,s:i,s:K,s:O,s:O,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "raw_page_bytes", (unsigned long long)slab->raw_page_bytes,
        "slot_stride", (unsigned long long)slab->slot_stride,
        "num_frames", slab->num_frames,
        "num_staging_slots", slab->num_staging_slots,
        "staging_total_bytes", (unsigned long long)slab->staging_total_bytes,
        "use_o_direct", slab->use_o_direct ? Py_True : Py_False,
        "cuda_registered", slab->cuda_registered ? Py_True : Py_False,
        "writes_ok", (unsigned long long)writes_ok,
        "reads_ok", (unsigned long long)reads_ok,
        "bytes_written", (unsigned long long)bytes_w,
        "bytes_read", (unsigned long long)bytes_r,
        "io_errors", (unsigned long long)io_err,
        "digest_errors", (unsigned long long)dig_err,
        "gen_errors", (unsigned long long)gen_err
    );
}

static void raise_slab_rc(int rc, cudaError_t cerr) {
    switch (rc) {
        case SLAB_ERR_CLOSED:
            PyErr_SetString(PyExc_RuntimeError, "NVMe slab closed during I/O");
            break;
        case SLAB_ERR_CUDA:
            PyErr_Format(PyExc_RuntimeError, "CUDA async copy error: %s", cudaGetErrorString(cerr));
            break;
        case SLAB_ERR_IO:
            PyErr_SetString(PyExc_OSError, "O_DIRECT pread/pwrite failed on NVMe slab");
            break;
        case SLAB_ERR_MAGIC:
            PyErr_SetString(PyExc_RuntimeError, "SlotMagicMismatch");
            break;
        case SLAB_ERR_FRAME_ID:
            PyErr_SetString(PyExc_RuntimeError, "FrameIdMismatch");
            break;
        case SLAB_ERR_GEN_MISMATCH:
            PyErr_SetString(PyExc_RuntimeError, "GenerationMismatch");
            break;
        case SLAB_ERR_KEY_MISMATCH:
            PyErr_SetString(PyExc_RuntimeError, "KeyDigestMismatch");
            break;
        case SLAB_ERR_CODEC_MISMATCH:
            PyErr_SetString(PyExc_RuntimeError, "CodecMismatch");
            break;
        case SLAB_ERR_BOUNDS:
            PyErr_SetString(PyExc_ValueError, "Frame index or payload size out of bounds");
            break;
        case SLAB_ERR_DIGEST_MISMATCH:
            PyErr_SetString(PyExc_RuntimeError, "DigestMismatch");
            break;
        default:
            PyErr_Format(PyExc_RuntimeError, "NVMe slab error (%d)", rc);
            break;
    }
}

/*
 * store_batch_raw(slab, stream_ptr, dev_ptrs_buf, sizes_buf, frame_ids_buf,
 *                 generations_buf, res_classes_buf, key_digests_buf, max_wave=8)
 *
 * All buffer arguments are C-contiguous 1D arrays (uint64 / uint32 / uint8).
 */
static PyObject *py_store_batch_raw(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned long long stream_ull = 0;
    Py_buffer dev_ptrs_b, sizes_b, frames_b, gens_b, rclass_b, keys_b;
    int max_wave = 8;

    if (!PyArg_ParseTuple(
            args, "OKy*y*y*y*y*y*|i",
            &cap, &stream_ull,
            &dev_ptrs_b, &sizes_b, &frames_b, &gens_b, &rclass_b, &keys_b,
            &max_wave)) {
        return NULL;
    }

    nvme_slab_t *slab = get_slab(cap);
    if (!slab) {
        goto release_err;
    }

    size_t n = (size_t)frames_b.len / sizeof(uint32_t);
    if ((size_t)dev_ptrs_b.len != n * sizeof(uint64_t) ||
        (size_t)sizes_b.len != n * sizeof(uint64_t) ||
        (size_t)gens_b.len != n * sizeof(uint64_t) ||
        (size_t)rclass_b.len != n * sizeof(uint8_t) ||
        (size_t)keys_b.len != n * sizeof(uint64_t)) {
        PyErr_SetString(PyExc_ValueError, "Mismatched batch buffer lengths in store_batch_raw");
        goto release_err;
    }

    if (n == 0) {
        PyBuffer_Release(&dev_ptrs_b);
        PyBuffer_Release(&sizes_b);
        PyBuffer_Release(&frames_b);
        PyBuffer_Release(&gens_b);
        PyBuffer_Release(&rclass_b);
        PyBuffer_Release(&keys_b);
        return PyLong_FromLong(0);
    }

    if (max_wave < 1) max_wave = 1;
    if (max_wave > 16) max_wave = 16;
    if (max_wave > slab->num_staging_slots / 2) {
        max_wave = slab->num_staging_slots / 2;
        if (max_wave < 1) max_wave = 1;
    }

    const uint64_t *dev_ptrs = (const uint64_t *)dev_ptrs_b.buf;
    const uint64_t *sizes = (const uint64_t *)sizes_b.buf;
    const uint32_t *frames = (const uint32_t *)frames_b.buf;
    const uint64_t *gens = (const uint64_t *)gens_b.buf;
    const uint8_t  *rclasses = (const uint8_t *)rclass_b.buf;
    const uint64_t *keys = (const uint64_t *)keys_b.buf;
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ull;

    int rc = SLAB_OK;
    cudaError_t cerr = cudaSuccess;
    uint64_t total_payload_bytes = 0;

    Py_BEGIN_ALLOW_THREADS
    size_t idx = 0;
    int slot_ids[16];
    while (idx < n && rc == SLAB_OK) {
        int want = (int)((n - idx) < (size_t)max_wave ? (n - idx) : (size_t)max_wave);
        int got = checkout_slots(slab, want, slot_ids);
        if (got <= 0) {
            rc = SLAB_ERR_CLOSED;
            break;
        }

        for (int k = 0; k < got; k++) {
            size_t i = idx + (size_t)k;
            uint64_t sz = sizes[i];
            if (frames[i] >= slab->num_frames || sz == 0 ||
                sizeof(slot_header_t) + (size_t)sz > slab->slot_stride) {
                rc = SLAB_ERR_BOUNDS;
                break;
            }
            uint8_t *slot_ptr = slab->staging_base + (size_t)slot_ids[k] * slab->slot_stride;
            cerr = cudaMemcpyAsync(
                slot_ptr + sizeof(slot_header_t),
                (const void *)(uintptr_t)dev_ptrs[i],
                (size_t)sz,
                cudaMemcpyDeviceToHost,
                stream
            );
            if (cerr != cudaSuccess) {
                rc = SLAB_ERR_CUDA;
                break;
            }
        }

        if (rc == SLAB_OK) {
            cerr = cudaStreamSynchronize(stream);
            if (cerr != cudaSuccess) {
                rc = SLAB_ERR_CUDA;
            }
        }

        if (rc == SLAB_OK) {
            for (int k = 0; k < got; k++) {
                size_t i = idx + (size_t)k;
                uint32_t fid = frames[i];
                size_t sz = (size_t)sizes[i];
                uint8_t *slot_ptr = slab->staging_base + (size_t)slot_ids[k] * slab->slot_stride;
                uint8_t *payload = slot_ptr + sizeof(slot_header_t);

                uint64_t digest = xxh64_hash(payload, sz, 0);
                size_t io_bytes = align_up_4k(sizeof(slot_header_t) + sz);
                if (io_bytes > sizeof(slot_header_t) + sz) {
                    memset(slot_ptr + sizeof(slot_header_t) + sz, 0,
                           io_bytes - (sizeof(slot_header_t) + sz));
                }

                slot_header_t *hdr = (slot_header_t *)slot_ptr;
                memset(hdr, 0, sizeof(*hdr));
                hdr->magic = SLOT_MAGIC;
                hdr->codec = 0; /* RAW */
                hdr->resource_class = rclasses[i];
                hdr->flags = 0;
                hdr->frame_id = fid;
                hdr->generation = gens[i];
                hdr->raw_bytes = (uint32_t)sz;
                hdr->payload_bytes = (uint32_t)sz;
                hdr->key_digest = keys[i];
                hdr->payload_digest = digest;

                off_t disk_off = (off_t)((uint64_t)(fid + 1U) * (uint64_t)slab->slot_stride);
                int wrc = aligned_pwrite_all(slab->fd, slot_ptr, io_bytes, disk_off);
                if (wrc != SLAB_OK) {
                    rc = wrc;
                    pthread_mutex_lock(&slab->lock);
                    slab->io_errors++;
                    pthread_mutex_unlock(&slab->lock);
                    break;
                }
                total_payload_bytes += (uint64_t)sz;
            }
        }

        release_slots(slab, slot_ids, got);
        idx += (size_t)got;
    }

    if (rc == SLAB_OK) {
        pthread_mutex_lock(&slab->lock);
        slab->writes_ok += (uint64_t)n;
        slab->bytes_written += total_payload_bytes;
        pthread_mutex_unlock(&slab->lock);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&dev_ptrs_b);
    PyBuffer_Release(&sizes_b);
    PyBuffer_Release(&frames_b);
    PyBuffer_Release(&gens_b);
    PyBuffer_Release(&rclass_b);
    PyBuffer_Release(&keys_b);

    if (rc != SLAB_OK) {
        raise_slab_rc(rc, cerr);
        return NULL;
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)total_payload_bytes);

release_err:
    PyBuffer_Release(&dev_ptrs_b);
    PyBuffer_Release(&sizes_b);
    PyBuffer_Release(&frames_b);
    PyBuffer_Release(&gens_b);
    PyBuffer_Release(&rclass_b);
    PyBuffer_Release(&keys_b);
    return NULL;
}

/*
 * load_batch_raw(slab, stream_ptr, dev_ptrs_buf, sizes_buf, frame_ids_buf,
 *                generations_buf, key_digests_buf, max_wave=8)
 */
static PyObject *py_load_batch_raw(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned long long stream_ull = 0;
    Py_buffer dev_ptrs_b, sizes_b, frames_b, gens_b, keys_b;
    int max_wave = 8;

    if (!PyArg_ParseTuple(
            args, "OKy*y*y*y*y*|i",
            &cap, &stream_ull,
            &dev_ptrs_b, &sizes_b, &frames_b, &gens_b, &keys_b,
            &max_wave)) {
        return NULL;
    }

    nvme_slab_t *slab = get_slab(cap);
    if (!slab) {
        goto release_err;
    }

    size_t n = (size_t)frames_b.len / sizeof(uint32_t);
    if ((size_t)dev_ptrs_b.len != n * sizeof(uint64_t) ||
        (size_t)sizes_b.len != n * sizeof(uint64_t) ||
        (size_t)gens_b.len != n * sizeof(uint64_t) ||
        (size_t)keys_b.len != n * sizeof(uint64_t)) {
        PyErr_SetString(PyExc_ValueError, "Mismatched batch buffer lengths in load_batch_raw");
        goto release_err;
    }

    if (n == 0) {
        PyBuffer_Release(&dev_ptrs_b);
        PyBuffer_Release(&sizes_b);
        PyBuffer_Release(&frames_b);
        PyBuffer_Release(&gens_b);
        PyBuffer_Release(&keys_b);
        return PyLong_FromLong(0);
    }

    if (max_wave < 1) max_wave = 1;
    if (max_wave > 16) max_wave = 16;
    if (max_wave > slab->num_staging_slots / 2) {
        max_wave = slab->num_staging_slots / 2;
        if (max_wave < 1) max_wave = 1;
    }

    const uint64_t *dev_ptrs = (const uint64_t *)dev_ptrs_b.buf;
    const uint64_t *sizes = (const uint64_t *)sizes_b.buf;
    const uint32_t *frames = (const uint32_t *)frames_b.buf;
    const uint64_t *gens = (const uint64_t *)gens_b.buf;
    const uint64_t *keys = (const uint64_t *)keys_b.buf;
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ull;

    int rc = SLAB_OK;
    cudaError_t cerr = cudaSuccess;
    uint64_t total_payload_bytes = 0;

    Py_BEGIN_ALLOW_THREADS
    size_t idx = 0;
    int slot_ids[16];
    while (idx < n && rc == SLAB_OK) {
        int want = (int)((n - idx) < (size_t)max_wave ? (n - idx) : (size_t)max_wave);
        int got = checkout_slots(slab, want, slot_ids);
        if (got <= 0) {
            rc = SLAB_ERR_CLOSED;
            break;
        }

        for (int k = 0; k < got; k++) {
            size_t i = idx + (size_t)k;
            uint32_t fid = frames[i];
            size_t expected_sz = (size_t)sizes[i];
            if (fid >= slab->num_frames || expected_sz == 0 ||
                sizeof(slot_header_t) + expected_sz > slab->slot_stride) {
                rc = SLAB_ERR_BOUNDS;
                break;
            }

            uint8_t *slot_ptr = slab->staging_base + (size_t)slot_ids[k] * slab->slot_stride;
            size_t io_bytes = align_up_4k(sizeof(slot_header_t) + expected_sz);
            off_t disk_off = (off_t)((uint64_t)(fid + 1U) * (uint64_t)slab->slot_stride);

            int rrc = aligned_pread_all(slab->fd, slot_ptr, io_bytes, disk_off);
            if (rrc != SLAB_OK) {
                rc = rrc;
                pthread_mutex_lock(&slab->lock);
                slab->io_errors++;
                pthread_mutex_unlock(&slab->lock);
                break;
            }

            const slot_header_t *hdr = (const slot_header_t *)slot_ptr;
            if (hdr->magic != SLOT_MAGIC) {
                rc = SLAB_ERR_MAGIC;
                break;
            }
            if (hdr->frame_id != fid) {
                rc = SLAB_ERR_FRAME_ID;
                break;
            }
            if (hdr->generation != gens[i]) {
                rc = SLAB_ERR_GEN_MISMATCH;
                pthread_mutex_lock(&slab->lock);
                slab->gen_errors++;
                pthread_mutex_unlock(&slab->lock);
                break;
            }
            if (hdr->key_digest != keys[i]) {
                rc = SLAB_ERR_KEY_MISMATCH;
                break;
            }
            if (hdr->codec != 0) {
                rc = SLAB_ERR_CODEC_MISMATCH;
                break;
            }
            if ((size_t)hdr->payload_bytes != expected_sz ||
                (size_t)hdr->raw_bytes != expected_sz) {
                rc = SLAB_ERR_BOUNDS;
                break;
            }

            const uint8_t *payload = slot_ptr + sizeof(slot_header_t);
            uint64_t actual_digest = xxh64_hash(payload, expected_sz, 0);
            if (actual_digest != hdr->payload_digest) {
                rc = SLAB_ERR_DIGEST_MISMATCH;
                pthread_mutex_lock(&slab->lock);
                slab->digest_errors++;
                pthread_mutex_unlock(&slab->lock);
                break;
            }

            cerr = cudaMemcpyAsync(
                (void *)(uintptr_t)dev_ptrs[i],
                payload,
                expected_sz,
                cudaMemcpyHostToDevice,
                stream
            );
            if (cerr != cudaSuccess) {
                rc = SLAB_ERR_CUDA;
                break;
            }
            total_payload_bytes += (uint64_t)expected_sz;
        }

        if (rc == SLAB_OK) {
            cerr = cudaStreamSynchronize(stream);
            if (cerr != cudaSuccess) {
                rc = SLAB_ERR_CUDA;
            }
        } else {
            /* Drain any already-enqueued H2D copies before releasing staging slots */
            cudaStreamSynchronize(stream);
        }

        release_slots(slab, slot_ids, got);
        idx += (size_t)got;
    }

    if (rc == SLAB_OK) {
        pthread_mutex_lock(&slab->lock);
        slab->reads_ok += (uint64_t)n;
        slab->bytes_read += total_payload_bytes;
        pthread_mutex_unlock(&slab->lock);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&dev_ptrs_b);
    PyBuffer_Release(&sizes_b);
    PyBuffer_Release(&frames_b);
    PyBuffer_Release(&gens_b);
    PyBuffer_Release(&keys_b);

    if (rc != SLAB_OK) {
        raise_slab_rc(rc, cerr);
        return NULL;
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)total_payload_bytes);

release_err:
    PyBuffer_Release(&dev_ptrs_b);
    PyBuffer_Release(&sizes_b);
    PyBuffer_Release(&frames_b);
    PyBuffer_Release(&gens_b);
    PyBuffer_Release(&keys_b);
    return NULL;
}

/*
 * Generic VTable codec hooks: write_encoded_slot & read_encoded_slot
 * Enables arbitrary custom KvPageCodec implementations without changing disk layout.
 */
static PyObject *py_write_encoded_slot(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned int frame_id = 0;
    unsigned long long generation = 0;
    unsigned int resource_class = 0;
    unsigned int codec_id = 0;
    unsigned int raw_bytes = 0;
    unsigned long long key_digest = 0;
    Py_buffer payload_b;

    if (!PyArg_ParseTuple(
            args, "OIKIIIKy*",
            &cap, &frame_id, &generation, &resource_class,
            &codec_id, &raw_bytes, &key_digest, &payload_b)) {
        return NULL;
    }

    nvme_slab_t *slab = get_slab(cap);
    if (!slab) {
        PyBuffer_Release(&payload_b);
        return NULL;
    }

    size_t plen = (size_t)payload_b.len;
    if (frame_id >= slab->num_frames || plen == 0 ||
        sizeof(slot_header_t) + plen > slab->slot_stride) {
        PyBuffer_Release(&payload_b);
        PyErr_SetString(PyExc_ValueError, "Frame ID or encoded payload length out of bounds");
        return NULL;
    }

    int rc = SLAB_OK;
    const uint8_t *src = (const uint8_t *)payload_b.buf;

    Py_BEGIN_ALLOW_THREADS
    int slot_idx = -1;
    if (checkout_slots(slab, 1, &slot_idx) <= 0) {
        rc = SLAB_ERR_CLOSED;
    } else {
        uint8_t *slot_ptr = slab->staging_base + (size_t)slot_idx * slab->slot_stride;
        uint8_t *dst_payload = slot_ptr + sizeof(slot_header_t);
        memcpy(dst_payload, src, plen);
        uint64_t digest = xxh64_hash(dst_payload, plen, 0);

        size_t io_bytes = align_up_4k(sizeof(slot_header_t) + plen);
        if (io_bytes > sizeof(slot_header_t) + plen) {
            memset(slot_ptr + sizeof(slot_header_t) + plen, 0,
                   io_bytes - (sizeof(slot_header_t) + plen));
        }

        slot_header_t *hdr = (slot_header_t *)slot_ptr;
        memset(hdr, 0, sizeof(*hdr));
        hdr->magic = SLOT_MAGIC;
        hdr->codec = (uint8_t)codec_id;
        hdr->resource_class = (uint8_t)resource_class;
        hdr->frame_id = frame_id;
        hdr->generation = (uint64_t)generation;
        hdr->raw_bytes = raw_bytes;
        hdr->payload_bytes = (uint32_t)plen;
        hdr->key_digest = (uint64_t)key_digest;
        hdr->payload_digest = digest;

        off_t disk_off = (off_t)((uint64_t)(frame_id + 1U) * (uint64_t)slab->slot_stride);
        rc = aligned_pwrite_all(slab->fd, slot_ptr, io_bytes, disk_off);
        release_slots(slab, &slot_idx, 1);

        pthread_mutex_lock(&slab->lock);
        if (rc == SLAB_OK) {
            slab->writes_ok++;
            slab->bytes_written += plen;
        } else {
            slab->io_errors++;
        }
        pthread_mutex_unlock(&slab->lock);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&payload_b);
    if (rc != SLAB_OK) {
        raise_slab_rc(rc, cudaSuccess);
        return NULL;
    }
    return PyLong_FromSize_t(plen);
}

static PyObject *py_read_encoded_slot(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned int frame_id = 0;
    unsigned long long expected_gen = 0;
    unsigned long long expected_key = 0;

    if (!PyArg_ParseTuple(args, "OIKK", &cap, &frame_id, &expected_gen, &expected_key)) {
        return NULL;
    }

    nvme_slab_t *slab = get_slab(cap);
    if (!slab) return NULL;
    if (frame_id >= slab->num_frames) {
        PyErr_SetString(PyExc_ValueError, "frame_id out of bounds");
        return NULL;
    }

    int rc = SLAB_OK;
    int slot_idx = -1;
    uint8_t codec_id = 0;
    uint8_t res_class = 0;
    uint32_t raw_bytes = 0;
    uint32_t payload_bytes = 0;

    Py_BEGIN_ALLOW_THREADS
    if (checkout_slots(slab, 1, &slot_idx) <= 0) {
        rc = SLAB_ERR_CLOSED;
    } else {
        uint8_t *slot_ptr = slab->staging_base + (size_t)slot_idx * slab->slot_stride;
        off_t disk_off = (off_t)((uint64_t)(frame_id + 1U) * (uint64_t)slab->slot_stride);
        rc = aligned_pread_all(slab->fd, slot_ptr, slab->slot_stride, disk_off);
        if (rc != SLAB_OK) {
            pthread_mutex_lock(&slab->lock);
            slab->io_errors++;
            pthread_mutex_unlock(&slab->lock);
        } else {
            const slot_header_t *hdr = (const slot_header_t *)slot_ptr;
            if (hdr->magic != SLOT_MAGIC) {
                rc = SLAB_ERR_MAGIC;
            } else if (hdr->frame_id != frame_id) {
                rc = SLAB_ERR_FRAME_ID;
            } else if (hdr->generation != (uint64_t)expected_gen) {
                rc = SLAB_ERR_GEN_MISMATCH;
                pthread_mutex_lock(&slab->lock);
                slab->gen_errors++;
                pthread_mutex_unlock(&slab->lock);
            } else if (hdr->key_digest != (uint64_t)expected_key) {
                rc = SLAB_ERR_KEY_MISMATCH;
            } else if (hdr->payload_bytes == 0 ||
                       sizeof(slot_header_t) + (size_t)hdr->payload_bytes > slab->slot_stride) {
                rc = SLAB_ERR_BOUNDS;
            } else {
                const uint8_t *payload = slot_ptr + sizeof(slot_header_t);
                uint64_t actual = xxh64_hash(payload, (size_t)hdr->payload_bytes, 0);
                if (actual != hdr->payload_digest) {
                    rc = SLAB_ERR_DIGEST_MISMATCH;
                    pthread_mutex_lock(&slab->lock);
                    slab->digest_errors++;
                    pthread_mutex_unlock(&slab->lock);
                } else {
                    codec_id = hdr->codec;
                    res_class = hdr->resource_class;
                    raw_bytes = hdr->raw_bytes;
                    payload_bytes = hdr->payload_bytes;
                    pthread_mutex_lock(&slab->lock);
                    slab->reads_ok++;
                    slab->bytes_read += payload_bytes;
                    pthread_mutex_unlock(&slab->lock);
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (rc != SLAB_OK) {
        if (slot_idx >= 0) release_slots(slab, &slot_idx, 1);
        raise_slab_rc(rc, cudaSuccess);
        return NULL;
    }

    const uint8_t *slot_ptr = slab->staging_base + (size_t)slot_idx * slab->slot_stride;
    PyObject *payload_obj = PyBytes_FromStringAndSize(
        (const char *)(slot_ptr + sizeof(slot_header_t)),
        (Py_ssize_t)payload_bytes
    );
    release_slots(slab, &slot_idx, 1);
    if (!payload_obj) return NULL;

    return Py_BuildValue("(IIIN)", (unsigned int)codec_id, (unsigned int)res_class,
                         (unsigned int)raw_bytes, payload_obj);
}

static PyMethodDef SlabIoMethods[] = {
    {"xxh64", py_xxh64, METH_VARARGS, "Compute 64-bit XXH64 digest."},
    {"open_slab", (PyCFunction)(void (*)(void))py_open_slab, METH_VARARGS | METH_KEYWORDS,
     "Open or create an O_DIRECT pre-allocated NVMe KV slab with pinned staging slots."},
    {"close_slab", py_close_slab, METH_VARARGS, "Close an NVMe KV slab."},
    {"slab_info", py_slab_info, METH_VARARGS, "Return slab geometry and I/O telemetry."},
    {"store_batch_raw", py_store_batch_raw, METH_VARARGS,
     "Zero-GIL async D2H + XxHash64 + O_DIRECT pwrite batch for RAW codec."},
    {"load_batch_raw", py_load_batch_raw, METH_VARARGS,
     "Zero-GIL O_DIRECT pread + XxHash64 verify + async H2D batch for RAW codec."},
    {"write_encoded_slot", py_write_encoded_slot, METH_VARARGS,
     "Write pre-encoded payload bytes into a slab frame via O_DIRECT."},
    {"read_encoded_slot", py_read_encoded_slot, METH_VARARGS,
     "Read and verify pre-encoded payload bytes from a slab frame via O_DIRECT."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef slab_io_module = {
    PyModuleDef_HEAD_INIT,
    "_slab_io",
    "Zero-GIL O_DIRECT NVMe KV-Cache Slab I/O engine for DGX Spark.",
    -1,
    SlabIoMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__slab_io(void) {
    return PyModule_Create(&slab_io_module);
}
