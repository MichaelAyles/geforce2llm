// A model of the Teensy's Doom zone for the host test. The host build is 64-bit, so Doom's structures (pointers)
// are bigger here than on the Teensy, and a zone of the Teensy's size says little. So the host's own zone is made
// large, and every Z_Malloc / Z_Free / Z_ChangeTag (z_zone.c, DG_ZONE_MODEL) is replayed here, on a block list run
// by the same first-fit rover algorithm as z_zone.c, with the sizes the Teensy would use:
//   - each block's header is the Teensy's memblock_t (24 bytes) and sizes are rounded to 4, not 8;
//   - an allocation of an array of structures holding pointers is resized to the Teensy's structure size, per call
//     site (the table below: element sizes from arm-none-eabi-gcc and gcc for the same headers);
//   - the zone is RAM2's block plus the RAM1 left over, as two regions with a static seam (Z_AddRegion).
// When the model has to purge a block (PU_CACHE and above), it frees the real block too, so Doom regenerates it as it
// would on the Teensy. When the model cannot place a block, the run ends as the Teensy's would: I_Error.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <elf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "z_zone.h"
#include "i_system.h"
#include "zone_model.h"

#define HDR      24                     // sizeof(memblock_t) on the Teensy
#define ZONEHDR  32                     // sizeof(memzone_t)
#define MINFRAG  64

typedef struct mb {
    int size, tag;
    void *real;
    struct mb *next, *prev;
} mb_t;

static mb_t head;                       // the block list's sentinel (memzone_t.blocklist), tag PU_STATIC
static mb_t *rover;
int zm_on;
static int zm_size;
static int locked, locked_peak;
static uint64_t unmatched_bytes, resized_saved;

// ---- real pointer -> model block
#define HBITS 17
static struct { void *k; mb_t *v; } *ht;

static uint32_t hslot(void *p) { return (uint32_t)(((uintptr_t)p >> 3) * 2654435761u) >> (32 - HBITS); }

static void hput(void *k, mb_t *v)
{
    uint32_t i = hslot(k);
    while (ht[i].k && ht[i].k != k)
        i = (i + 1) & ((1u << HBITS) - 1);
    ht[i].k = k;
    ht[i].v = v;
}

static mb_t *hget(void *k)
{
    uint32_t i = hslot(k);
    while (ht[i].k) {
        if (ht[i].k == k)
            return ht[i].v;
        i = (i + 1) & ((1u << HBITS) - 1);
    }
    return NULL;
}

static void hdel(void *k)                       // backward-shift deletion (linear probing)
{
    uint32_t m = (1u << HBITS) - 1, i = hslot(k);
    while (ht[i].k && ht[i].k != k)
        i = (i + 1) & m;
    if (!ht[i].k)
        return;
    uint32_t j = i;
    for (;;) {
        ht[i].k = NULL;
        for (;;) {
            j = (j + 1) & m;
            if (!ht[j].k)
                return;
            uint32_t h = hslot(ht[j].k);
            if (i <= j ? (i < h && h <= j) : (i < h || h <= j))
                continue;
            break;
        }
        ht[i] = ht[j];
        i = j;
    }
}

// ---- the Teensy's sizes. A rule matches a call site by function name, or by file:line where one function makes
// several kinds of allocation; it resizes an allocation of n x64-byte elements (or, exact, of one) to n arm-byte ones.
typedef struct { const char *site; int x64, arm, exact; } rule_t;
static const rule_t rules[] = {
    {"P_LoadSegs", 56, 32, 0},          {"P_LoadSubsectors", 16, 8, 0},     {"P_LoadSectors", 128, 88, 0},
    {"P_LoadLineDefs", 88, 64, 0},      {"P_LoadSideDefs", 24, 20, 0},      {"P_LoadBlockMap", 8, 4, 0},
    {"P_GroupLines", 8, 4, 0},          {"P_SpawnMobj", 224, 156, 1},
    {"EV_DoFloor", 64, 44, 1},          {"EV_BuildStairs", 64, 44, 1},      {"EV_DoDonut", 64, 44, 1},
    {"EV_DoCeiling", 72, 48, 1},        {"EV_DoPlat", 72, 52, 1},           {"EV_DoDoor", 64, 40, 1},
    {"EV_DoLockedDoor", 64, 40, 1},     {"EV_VerticalDoor", 64, 40, 1},     {"P_SpawnDoorCloseIn30", 64, 40, 1},
    {"P_SpawnDoorRaiseIn5Mins", 64, 40, 1},
    {"P_SpawnFireFlicker", 48, 28, 1},  {"P_SpawnLightFlash", 56, 36, 1},   {"P_SpawnStrobeFlash", 56, 36, 1},
    {"P_SpawnGlowingLight", 48, 28, 1},
    {"P_UnArchiveThinkers", 224, 156, 1},
    {"P_UnArchiveSpecials", 72, 52, 1}, {"P_UnArchiveSpecials", 64, 44, 1}, {"P_UnArchiveSpecials", 56, 36, 1},
    {"P_UnArchiveSpecials", 48, 28, 1},
    {"S_Init", 24, 12, 0},              {"GenerateTextureHashTable", 8, 4, 0},
    {"r_data.c:522", 8, 4, 0},          {"r_data.c:523", 8, 4, 0},          {"r_data.c:524", 8, 4, 0},
    {"r_data.c:525", 8, 4, 0},          {"r_data.c:572", -8, 0, 0},         // texture_t: one pointer less
    {"r_things.c:192", 16, 8, 0},       {"wi_stuff.c:1714", 8, 4, 0},       {"wi_stuff.c:1719", 8, 4, 0},
};
#define NRULES ((int)(sizeof rules / sizeof rules[0]))

// files whose other allocations hold no pointers (same size on both), so they are not counted as unmatched
static const char *same[] = {"p_setup.c", "r_data.c", "r_things.c", "w_wad.c", "st_stuff.c", "r_draw.c", "gpu_render.c",
                             "g_game.c", "f_wipe.c", "m_misc.c", "d_main.c", "v_video.c", "p_saveg.c", "memio.c"};

#define NSITES 512
typedef struct { void *pc; char func[64], line[64]; int nopointers; } site_t;
static site_t sites[NSITES];
static int nsites;

static const site_t *site_of(void *pc)
{
    for (int i = 0; i < nsites; i++)
        if (sites[i].pc == pc)
            return &sites[i];
    static site_t unknown;
    site_t *st = nsites < NSITES ? &sites[nsites++] : &unknown;
    memset(st, 0, sizeof *st);
    st->pc = pc;
    Dl_info di;
    if (dladdr(pc, &di) && di.dli_fname) {
        uintptr_t a = (uintptr_t)pc - 1;            // inside the call instruction
        if (((const Elf64_Ehdr *)di.dli_fbase)->e_type != ET_EXEC)
            a -= (uintptr_t)di.dli_fbase;           // position-independent: an offset in the file
        char cmd[1024], out[512];
        snprintf(cmd, sizeof cmd, "addr2line -f -e '%s' %#lx", di.dli_fname, (unsigned long)a);
        FILE *p = popen(cmd, "r");
        if (p) {
            if (fgets(out, sizeof out, p)) {
                out[strcspn(out, "\n")] = 0;
                snprintf(st->func, sizeof st->func, "%s", out);
            }
            if (fgets(out, sizeof out, p)) {
                out[strcspn(out, "\n ")] = 0;
                const char *base = strrchr(out, '/');
                snprintf(st->line, sizeof st->line, "%s", base ? base + 1 : out);
            }
            pclose(p);
        }
    }
    for (size_t i = 0; i < sizeof same / sizeof same[0]; i++)
        if (!strncmp(st->line, same[i], strlen(same[i])))
            st->nopointers = 1;
    return st;
}

static int arm_size(int size, void *pc)
{
    const site_t *st = site_of(pc);
    int matched = 0;
    for (int i = 0; i < NRULES; i++) {
        const rule_t *u = &rules[i];
        if (strcmp(u->site, strchr(u->site, ':') ? st->line : st->func))
            continue;
        matched = 1;
        int a;
        if (u->x64 < 0)
            a = size + u->x64;
        else if (u->exact ? size == u->x64 : size % u->x64 == 0)
            a = size / u->x64 * u->arm;
        else
            continue;
        resized_saved += size - a;
        return a;
    }
    if (!matched && !st->nopointers) {
        unmatched_bytes += size;
        static int warned;
        if (getenv("ZONE_MODEL_VERBOSE") && warned++ < 50)
            fprintf(stderr, "zone model: no rule for %s (%s), %d bytes kept\n", st->func, st->line, size);
    }
    return size;
}

// ---- the allocator (z_zone.c's, on the model's blocks)
static void account(int tag, int size)
{
    if (tag != PU_FREE && tag < PU_PURGELEVEL) {
        locked += size;
        if (locked > locked_peak)
            locked_peak = locked;
    }
}

static void mfree(mb_t *block)
{
    account(block->tag, -block->size);
    if (block->real)
        hdel(block->real);
    block->tag = PU_FREE;
    block->real = NULL;
    mb_t *other = block->prev;
    if (other->tag == PU_FREE) {
        other->size += block->size;
        other->next = block->next;
        other->next->prev = other;
        if (block == rover)
            rover = other;
        free(block);
        block = other;
    }
    other = block->next;
    if (other->tag == PU_FREE) {
        block->size += other->size;
        block->next = other->next;
        block->next->prev = block;
        if (other == rover)
            rover = block;
        free(other);
    }
}

static mb_t *new_block(int size, int tag, mb_t *prev, mb_t *next)
{
    mb_t *b = calloc(1, sizeof *b);
    b->size = size;
    b->tag = tag;
    b->prev = prev;
    b->next = next;
    return b;
}

static void mmalloc(void *real, int size, int tag)
{
    size = (size + 3) & ~3;
    size += HDR;
    mb_t *base = rover;
    if (base->prev->tag == PU_FREE)
        base = base->prev;
    mb_t *rv = base, *start = base->prev;
    do {
        if (rv == start) {
            int lf = 0, fp = 0;
            for (mb_t *b = head.next; b != &head; b = b->next) {
                if (b->tag == PU_FREE && b->size > lf)
                    lf = b->size;
                if (b->tag == PU_FREE || b->tag >= PU_PURGELEVEL)
                    fp += b->size;
            }
            I_Error("Z_Malloc: failed on allocation of %i bytes (Teensy zone model: %d KB, %d KB locked, %d KB free "
                    "or purgeable, largest free %d bytes)", size, zm_size / 1024, locked / 1024, fp / 1024, lf);
        }
        if (rv->tag != PU_FREE) {
            if (rv->tag < PU_PURGELEVEL)
                base = rv = rv->next;
            else {
                // purge: here and in the real zone (Doom's user pointer is cleared, as on the Teensy)
                void *r = rv->real;
                base = base->prev;
                mfree(rv);
                if (r)
                    Z_Free(r);
                base = base->next;
                rv = base->next;
            }
        } else
            rv = rv->next;
    } while (base->tag != PU_FREE || base->size < size);
    int extra = base->size - size;
    if (extra > MINFRAG) {
        mb_t *nb = new_block(extra, PU_FREE, base, base->next);
        base->next->prev = nb;
        base->next = nb;
        base->size = size;
    }
    base->tag = tag;
    base->real = real;
    account(tag, base->size);
    hput(real, base);
    rover = base->next;
}

void zm_init(int region1, int region2)
{
    ht = calloc(1u << HBITS, sizeof *ht);
    head.tag = PU_STATIC;
    mb_t *b = new_block(region1 - ZONEHDR, PU_FREE, &head, &head);
    head.next = head.prev = b;
    rover = b;
    zm_size = region1;
    if (region2 >= 2 * HDR + MINFRAG) {
        region2 &= ~3;
        mb_t *seam = new_block(HDR, PU_STATIC, b, NULL);
        mb_t *f = new_block(region2 - HDR, PU_FREE, seam, &head);
        seam->next = f;
        b->next = seam;
        head.prev = f;
        zm_size += region2;
    }
    zm_on = 1;
}

void DG_ZoneModel(int op, void *ptr, int size, int tag, void *caller)
{
    if (!zm_on)
        return;
    if (op == 1)
        mmalloc(ptr, arm_size(size, caller), tag);
    else {
        mb_t *b = hget(ptr);
        if (!b)
            return;                     // freed by the model's own purge
        if (op == 2)
            mfree(b);
        else {
            account(b->tag, -b->size);
            b->tag = tag;
            account(b->tag, b->size);
        }
    }
}

void zm_stats(int *lck, int *peak, int *free_or_purgeable, int *largest_free, int *total)
{
    int fp = 0, lf = 0;
    for (mb_t *b = head.next; b != &head; b = b->next) {
        if (b->tag == PU_FREE || b->tag >= PU_PURGELEVEL)
            fp += b->size;
        if (b->tag == PU_FREE && b->size > lf)
            lf = b->size;
    }
    *lck = locked;
    *peak = locked_peak;
    *free_or_purgeable = fp;
    *largest_free = lf;
    *total = zm_size;
}

void zm_report(void)
{
    if (!zm_on)
        return;
    int l, p, fp, lf, t;
    zm_stats(&l, &p, &fp, &lf, &t);
    printf("host: Teensy zone model %d KB: non-purgeable now %d KB, peak %d KB; free or purgeable %d KB, largest free "
           "%d KB (%llu KB smaller than here, %llu KB at call sites without a rule)\n", t / 1024, l / 1024, p / 1024,
           fp / 1024, lf / 1024, (unsigned long long)(resized_saved / 1024), (unsigned long long)(unmatched_bytes / 1024));
}
