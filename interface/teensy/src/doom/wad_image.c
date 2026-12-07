// WAD image in a flash region: check and pack (wad_image.h). host/doom_wad.py packs the same way.
#include <stdlib.h>
#include <string.h>
#include "wad_image.h"

static uint32_t crc_table[256];

uint32_t wadimg_crc32(uint32_t crc, const void *data, size_t n)
{
    if (!crc_table[1]) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++)
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
    }
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    while (n--)
        crc = crc_table[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

static uint32_t rd32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static void wr32(uint8_t *p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }

void wadimg_make_header(wadimg_header_t *h, uint32_t size, uint32_t crc, uint32_t src_size, uint32_t src_crc,
                        const char *name)
{
    memset(h, 0, sizeof *h);
    memcpy(h->magic, WADIMG_MAGIC, sizeof WADIMG_MAGIC);
    h->size = size;
    h->crc = crc;
    h->src_size = src_size;
    h->src_crc = src_crc;
    strncpy(h->name, name ? name : "", sizeof h->name - 1);
    h->hdr_crc = wadimg_crc32(0, h, offsetof(wadimg_header_t, hdr_crc));
}

const char *wadimg_check(const uint8_t *region, uint32_t region_size, int full_crc, const uint8_t **wad,
                         uint32_t *size)
{
    wadimg_header_t h;
    memcpy(&h, region, sizeof h);
    if (memcmp(h.magic, WADIMG_MAGIC, sizeof WADIMG_MAGIC))
        return "no WAD image (header magic)";
    if (h.hdr_crc != wadimg_crc32(0, &h, offsetof(wadimg_header_t, hdr_crc)))
        return "header CRC";
    if (h.size < 12 || h.size > region_size - WADIMG_DATA_OFFSET)
        return "size";
    const uint8_t *w = region + WADIMG_DATA_OFFSET;
    if (memcmp(w, "IWAD", 4) && memcmp(w, "PWAD", 4))
        return "not a WAD";
    uint32_t n = rd32(w + 4), dir = rd32(w + 8);
    if (dir % WADIMG_ALIGN || dir > h.size || n > (h.size - dir) / 16)
        return "directory";
    if (full_crc && wadimg_crc32(0, w, h.size) != h.crc)
        return "data CRC";
    *wad = w;
    *size = h.size;
    return 0;
}

// --- packing

typedef struct {
    wadimg_write_fn wr;
    void *ctx;
    uint32_t pos, max, crc;
    const char *err;
} out_t;

static void put(out_t *o, const void *buf, uint32_t n)
{
    if (o->err || !n)
        return;
    if (o->pos + n > o->max || o->pos + n < o->pos) {
        o->err = "packed WAD does not fit the flash region";
        return;
    }
    if (o->wr(o->ctx, buf, n)) {
        o->err = "write failed";
        return;
    }
    o->crc = wadimg_crc32(o->crc, buf, n);
    o->pos += n;
}

static void pad(out_t *o)
{
    static const uint8_t zero[WADIMG_ALIGN];
    put(o, zero, (WADIMG_ALIGN - o->pos % WADIMG_ALIGN) % WADIMG_ALIGN);
}

const char *wadimg_pack(wadimg_read_fn rd, void *rctx, uint32_t src_size, wadimg_write_fn wr, void *wctx,
                        uint32_t max_size, uint32_t *out_size, uint32_t *out_crc, void *work, uint32_t work_size)
{
    uint8_t hdr[12];
    if (src_size < 12 || rd(rctx, 0, hdr, 12))
        return "cannot read the WAD header";
    if (memcmp(hdr, "IWAD", 4) && memcmp(hdr, "PWAD", 4))
        return "not a WAD (no IWAD/PWAD id)";
    uint32_t n = rd32(hdr + 4), dirofs = rd32(hdr + 8);
    if (n == 0 || n > 65534 || dirofs > src_size || n > (src_size - dirofs) / 16)
        return "bad WAD directory";
    uint8_t *dir = (uint8_t *)work, *own = 0;
    if (!dir) {
        dir = own = (uint8_t *)malloc(16 * n);
        if (!dir)
            return "out of memory for the directory";
    } else if (work_size < 16 * n) {
        return "too many lumps for the work buffer";
    }
    if (rd(rctx, dirofs, dir, 16 * n)) {
        free(own);
        return "cannot read the WAD directory";
    }
    // new offsets: header (padded to 16), then the lumps, each aligned
    uint32_t pos = 16, newdir;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t *e = dir + 16 * i;
        uint32_t fp = rd32(e), sz = rd32(e + 4);
        if (sz > src_size || fp > src_size - sz) {
            free(own);
            return "lump outside the file";
        }
        pos = (pos + WADIMG_ALIGN - 1) / WADIMG_ALIGN * WADIMG_ALIGN;
        pos += sz;
    }
    newdir = (pos + WADIMG_ALIGN - 1) / WADIMG_ALIGN * WADIMG_ALIGN;

    out_t o = {wr, wctx, 0, max_size, 0, 0};
    uint8_t h[12];
    memcpy(h, hdr, 4);
    wr32(h + 4, n);
    wr32(h + 8, newdir);
    put(&o, h, 12);
    pad(&o);
    uint8_t buf[512];
    for (uint32_t i = 0; i < n && !o.err; i++) {
        uint8_t *e = dir + 16 * i;
        uint32_t fp = rd32(e), sz = rd32(e + 4);
        pad(&o);
        wr32(e, o.pos);                         // the directory gets the new offset
        for (uint32_t done = 0; done < sz && !o.err; ) {
            uint32_t k = sz - done < sizeof buf ? sz - done : sizeof buf;
            if (rd(rctx, fp + done, buf, k)) {
                o.err = "read failed";
                break;
            }
            put(&o, buf, k);
            done += k;
        }
    }
    pad(&o);
    if (!o.err && o.pos != newdir)
        o.err = "internal: directory offset";
    put(&o, dir, 16 * n);
    free(own);
    if (o.err)
        return o.err;
    *out_size = o.pos;
    *out_crc = o.crc;
    return 0;
}
