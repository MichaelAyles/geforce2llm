// The WAD as Doom uses it in place: a "packed" copy of a WAD file in a flash region, behind a header.
//
//   region + 0                    wadimg_header_t (the rest of the 4 KB sector is 0xFF)
//   region + WADIMG_DATA_OFFSET   the packed WAD: the same lumps, in the same order, each starting on an 8-byte
//                                 boundary (zero padding between), then the directory (also 8-byte aligned) with
//                                 the new offsets. Doom casts lumps to structs of shorts and ints, so they must be
//                                 aligned; in a WAD file they need not be.
//
// The header is written last, so a region whose header checks out holds a complete image. Packing is done by
// wadimg_pack (here, for the Teensy's SD card path and the host test) or by host/doom_wad.py (USB upload): the two
// give the same bytes.
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WADIMG_MAGIC "DGWAD01"
#define WADIMG_DATA_OFFSET 4096u
#define WADIMG_ALIGN 8u

typedef struct {
    char magic[8];          // WADIMG_MAGIC, NUL terminated
    uint32_t size;          // bytes of packed WAD at WADIMG_DATA_OFFSET
    uint32_t crc;           // CRC-32 of them
    uint32_t src_size;      // the WAD file it was packed from: size
    uint32_t src_crc;       // and CRC-32 (0 if not known)
    char name[32];          // and name (NUL terminated)
    uint32_t hdr_crc;       // CRC-32 of the bytes above
} wadimg_header_t;

uint32_t wadimg_crc32(uint32_t crc, const void *data, size_t n);   // crc 0 to start

// Is there a valid image in region (region_size bytes)? With full_crc, the packed data's CRC is checked too
// (4 MB of flash: tens of ms). On success *wad / *size are the packed WAD. Returns 0, or a reason (string).
const char *wadimg_check(const uint8_t *region, uint32_t region_size, int full_crc, const uint8_t **wad,
                         uint32_t *size);

// Pack a WAD file. rd(ctx, offset, buf, n) reads the source (returns 0 on success); wr(ctx, buf, n) appends to the
// output (returns 0 on success). Output is at most max_size bytes. *out_size, *out_crc: the packed WAD's.
// Returns 0, or a reason. The directory (16 bytes a lump) is read into work (work_size bytes), or into memory from
// malloc if work is NULL.
typedef int (*wadimg_read_fn)(void *ctx, uint32_t offset, void *buf, uint32_t n);
typedef int (*wadimg_write_fn)(void *ctx, const void *buf, uint32_t n);
const char *wadimg_pack(wadimg_read_fn rd, void *rctx, uint32_t src_size, wadimg_write_fn wr, void *wctx,
                        uint32_t max_size, uint32_t *out_size, uint32_t *out_crc, void *work, uint32_t work_size);

// Fill in a header (magic, sizes, CRCs, name, hdr_crc).
void wadimg_make_header(wadimg_header_t *h, uint32_t size, uint32_t crc, uint32_t src_size, uint32_t src_crc,
                        const char *name);

#ifdef __cplusplus
}
#endif
