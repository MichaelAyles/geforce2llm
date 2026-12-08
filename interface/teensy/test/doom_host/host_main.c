// Host test for the Teensy Doom port: the same Doom core (src/doom/core), WAD packing (wad_image.c) and frame push
// (dg_video.c) as the firmware, built with gcc, against a fake j3link (j3link_fake.c) that draws into a 640x480 8-bit
// framebuffer. Memory is held to the Teensy's: the zone is a fixed-size block (--zone, KB), the WAD is packed into
// an mmap'd "flash" region of the Teensy region's size that is then made read-only, so any write into a lump
// crashes here as it would fault on the Teensy. Time is simulated (one tic, 1/35 s, per frame), so runs are
// repeatable and fast.
//
//   doom_host --wad doom1.wad [--zone 400] [--zone2 KB] [--tzone KB --tzone2 KB] [--frames 600] [--shot 50,300]
//             [--out dir] [--mode 0|1|2] [--key FRAME:KEY:FRAMES]... [--csv frames.csv] [-- doom arguments, e.g. -warp 1 1]
//   doom_host --wad doom1.wad --dump-image packed.bin     the packed image only (compare with host/doom_wad.py --pack)
//
// KEY: up down left right fire use enter esc tab space shift alt, or a single character. Prints the zone use and
// the link writes per frame; writes PPM screenshots (the framebuffer through the DAC) to --out.
//
// Memory: this build is 64-bit, so Doom's structures are bigger than on the Teensy. --tzone / --tzone2 (KB of RAM2,
// KB of RAM1 left over: the @MEM line at boot) run a model of the Teensy's zone next to this one (zone_model.c):
// every allocation is replayed there with the Teensy's sizes, and a run that would run out of zone on the Teensy
// ends here the same way. --zone then only needs to be big enough not to purge first.
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "doomgeneric.h"
#include "doomkeys.h"
#include "doomstat.h"
#include "z_zone.h"
#include "doom_platform.h"
#include "wad_image.h"
#include "j3link.h"
#include "j3link_fake.h"
#include "zone_model.h"
#ifdef DOOM_GPU
#include <stdarg.h>
#include "gpu_render.h"
#include "nv11_fake.h"

static uint64_t gpu_clock;
uint32_t gpu_micros(void) { return (uint32_t)(gpu_clock++); }      // advances on every call: timeouts end

void gpu_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}
#endif

#define FLASH_REGION_SIZE 0x4C0000u     // as on the Teensy: 0x60300000 .. 0x607C0000

const uint8_t *dg_wad;
uint32_t dg_wad_size;

static int zone_kb = 400;
static int zone2_kb;                    // a second region, as the Teensy adds what RAM1 has left
static int tzone_kb, tzone2_kb;         // the Teensy zone model (zone_model.c): RAM2 block, RAM1 left over
static int frames_max = 600;
static const char *outdir = ".";
static uint64_t now_us;                 // simulated clock
static int frame_no;
static FILE *csv;
static const char *dump_image;          // --dump-image: write the packed WAD here and stop

#define MAX_SHOTS 64
static int shots[MAX_SHOTS], nshots;

typedef struct { int frame, key, len; } keyev_t;
#define MAX_KEYS 256
static keyev_t keys[MAX_KEYS];
static int nkeys;

// key events due, as a queue
static struct { int pressed; unsigned char key; } kq[64];
static int kq_head, kq_tail;

static int key_code(const char *s)
{
    static const struct { const char *n; int k; } names[] = {
        {"up", KEY_UPARROW}, {"down", KEY_DOWNARROW}, {"left", KEY_LEFTARROW}, {"right", KEY_RIGHTARROW},
        {"fire", KEY_FIRE}, {"use", KEY_USE}, {"enter", KEY_ENTER}, {"esc", KEY_ESCAPE}, {"tab", KEY_TAB},
        {"space", ' '}, {"shift", KEY_RSHIFT}, {"alt", KEY_RALT}, {"strafel", KEY_STRAFE_L},
        {"strafer", KEY_STRAFE_R},
    };
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(s, names[i].n))
            return names[i].k;
    if (strlen(s) == 1)
        return (unsigned char)s[0];
    fprintf(stderr, "unknown key %s\n", s);
    exit(2);
}

// ---------------------------------------------------------------- platform (doom_platform.h, doomgeneric.h)

static int rd_file(void *ctx, uint32_t off, void *buf, uint32_t n)
{
    FILE *f = (FILE *)ctx;
    return fseek(f, off, SEEK_SET) || fread(buf, 1, n, f) != n;
}

typedef struct { uint8_t *p; uint32_t pos, max; } memw_t;

static int wr_mem(void *ctx, const void *buf, uint32_t n)
{
    memw_t *w = (memw_t *)ctx;
    if (w->pos + n > w->max)
        return 1;
    memcpy(w->p + w->pos, buf, n);
    w->pos += n;
    return 0;
}

static void load_wad(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "%s: %s\n", path, strerror(errno));
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    uint32_t src_size = (uint32_t)ftell(f);
    uint8_t *region = mmap(NULL, FLASH_REGION_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }
    memset(region, 0xFF, FLASH_REGION_SIZE);          // erased flash
    memw_t w = {region + WADIMG_DATA_OFFSET, 0, FLASH_REGION_SIZE - WADIMG_DATA_OFFSET};
    uint32_t size, crc;
    const char *err = wadimg_pack(rd_file, f, src_size, wr_mem, &w, w.max, &size, &crc, NULL, 0);
    fclose(f);
    if (err) {
        fprintf(stderr, "packing %s: %s\n", path, err);
        exit(1);
    }
    const char *base = strrchr(path, '/');
    wadimg_header_t h;
    wadimg_make_header(&h, size, crc, src_size, 0, base ? base + 1 : path);
    memcpy(region, &h, sizeof h);
    mprotect(region, FLASH_REGION_SIZE, PROT_READ);  // flash: a write into a lump faults
    err = wadimg_check(region, FLASH_REGION_SIZE, 1, &dg_wad, &dg_wad_size);
    if (err) {
        fprintf(stderr, "image check: %s\n", err);
        exit(1);
    }
    printf("host: %s (%u bytes) packed to %u bytes (CRC %08X) in a %u KB read-only flash region\n", path,
           src_size, size, crc, FLASH_REGION_SIZE / 1024);
    if (dump_image) {
        FILE *o = fopen(dump_image, "wb");
        if (!o || fwrite(dg_wad, 1, dg_wad_size, o) != dg_wad_size) {
            fprintf(stderr, "%s: cannot write\n", dump_image);
            exit(1);
        }
        fclose(o);
        printf("host: packed image written to %s\n", dump_image);
        exit(0);
    }
}

unsigned char *DG_ZoneBase(int *size)
{
    *size = zone_kb * 1024;
    unsigned char *p = malloc(*size);
    if (!p) {
        fprintf(stderr, "no memory for the zone\n");
        exit(1);
    }
    printf("host: zone %d KB\n", zone_kb);
    return p;
}

void DG_ZoneExtra(void)
{
    if (tzone_kb > 0) {
        zm_init(tzone_kb * 1024, tzone2_kb * 1024);
        printf("host: Teensy zone model: %d KB + %d KB\n", tzone_kb, tzone2_kb);
    }
    if (zone2_kb > 0) {
        void *p = malloc(zone2_kb * 1024);
        Z_AddRegion(p, zone2_kb * 1024);
        printf("host: second zone region %d KB\n", zone2_kb);
    }
}

static void report(void);

void DG_Exit(int code)
{
    printf("host: DG_Exit(%d) at frame %d\n", code, frame_no);
    report();
    exit(code ? 1 : 0);
}

void DG_Init(void)
{
    j3_init();
    j3_enable();
    dg_video_init();
}

static const char *state_name(int gs)
{
    switch (gs) {
    case GS_LEVEL: return "level";
    case GS_INTERMISSION: return "intermission";
    case GS_FINALE: return "finale";
    case GS_DEMOSCREEN: return "demoscreen";
    default: return "?";
    }
}

// per game state: frames, dwords, max
static struct { uint64_t frames, dwords, max, moving_frames, moving_dwords; } per_state[4];

void DG_DrawFrame(void)
{
#ifdef DOOM_GPU
    static int gpu_tried;
    if (!gpu_tried) {                   // the textures are loaded (R_Init) by the first frame
        gpu_tried = 1;
        extern int gpu_debug;
        if (getenv("GPU_DEBUG"))
            gpu_debug = atoi(getenv("GPU_DEBUG"));
        if (gpu_debug & 64) ; else if (gpu_init())
            printf("host: gpu_init failed: software renderer\n");
        if (getenv("GPU_PRESENT"))          // 0 page flip, 1 copy FB1 -> FB0, 2 draw into FB0
            gpu_set_present(atoi(getenv("GPU_PRESENT")));
    }
    if (getenv("GPU_CARVE") && frame_no + 1 == atoi(getenv("GPU_CARVE"))) {
        extern void gpu_dump_carve(const char *);
        char p[512]; snprintf(p, sizeof p, "%s/carve.txt", outdir); gpu_dump_carve(p);
    }
    if (dg_gpu_active) {
        uint64_t px = nvf_stats.pixels;
        extern uint32_t gpu_sky_polys;
        static uint32_t sky0;
        if (gpu_sky_polys != sky0 && getenv("GPU_SKY"))
            printf("host: frame %d: %u sky polygons\n", frame_no + 1, gpu_sky_polys - sky0);
        sky0 = gpu_sky_polys;
        gpu_frame(I_VideoBuffer);
        if (csv)
            fprintf(csv, "#gpu,%d,%u,%u,%u,%u,%u,%u,%llu,%u\n", frame_no + 1, gpu_stats.dwords, gpu_stats.ovl_dwords,
                    gpu_stats.subsectors, gpu_stats.quads, gpu_stats.polys, gpu_stats.sprites,
                    (unsigned long long)(nvf_stats.pixels - px), gpu_stats.clips);
    } else
#endif
    dg_video_frame(I_VideoBuffer);
    frame_no++;
    now_us += 1000000 / TICRATE;
    int gs = gamestate >= 0 && gamestate < 4 ? gamestate : 0;
    per_state[gs].frames++;
    per_state[gs].dwords += dg_video_stats.dwords;
    if (dg_video_stats.dwords > per_state[gs].max)
        per_state[gs].max = dg_video_stats.dwords;
    if (csv)
        fprintf(csv, "%d,%s,%s,%u,%u\n", frame_no, state_name(gs), demoplayback ? "demo" : "",
                dg_video_stats.dwords, dg_video_stats.runs);
    for (int i = 0; i < nshots; i++)
        if (shots[i] == frame_no) {
            char path[512];
            snprintf(path, sizeof path, "%s/frame_%05d.ppm", outdir, frame_no);
            fake_write_ppm(path);
            printf("host: frame %d (%s%s): %s, %u dwords, %u runs\n", frame_no, state_name(gs),
                   demoplayback ? ", demo" : "", path, dg_video_stats.dwords, dg_video_stats.runs);
        }
    for (int i = 0; i < nkeys; i++) {
        if (keys[i].frame == frame_no || keys[i].frame + keys[i].len == frame_no) {
            int pressed = keys[i].frame == frame_no;
            kq[kq_tail % 64].pressed = pressed;
            kq[kq_tail % 64].key = keys[i].key;
            kq_tail++;
        }
    }
}

void DG_SleepMs(uint32_t ms)
{
    now_us += ms * 1000ull;
}

uint32_t DG_GetTicksMs(void)
{
    return (uint32_t)(now_us / 1000);
}

int DG_GetKey(int *pressed, unsigned char *key)
{
    if (kq_head == kq_tail)
        return 0;
    *pressed = kq[kq_head % 64].pressed;
    *key = kq[kq_head % 64].key;
    kq_head++;
    return 1;
}

void DG_SetWindowTitle(const char *title)
{
    (void)title;
}

// ---------------------------------------------------------------- report

static void report(void)
{
    int locked, peak, fp, lf;
    Z_CheckHeap();                      // I_Error if the block list is broken
    Z_Stats(&locked, &peak, &fp, &lf);
    printf("host: zone %d+%d KB: non-purgeable now %d KB, peak %d KB; free or purgeable %d KB, largest free %d KB\n",
           zone_kb, zone2_kb, locked / 1024, peak / 1024, fp / 1024, lf / 1024);
    zm_report();
    printf("host: video mode %d, %u frames, %llu pixel dwords in all, %u palette loads; link writes %llu memory, "
           "%llu I/O, %llu stray\n", dg_video_mode, dg_video_stats.frames,
           (unsigned long long)dg_video_stats.dwords_total, dg_video_stats.palette_loads,
           (unsigned long long)fake_counts.mem_writes, (unsigned long long)fake_counts.io_writes,
           (unsigned long long)fake_counts.stray_writes);
#ifdef DOOM_GPU
    printf("host: GPU %u frames, %llu push dwords (%.0f a frame), fake card: %llu methods, %llu prims, %llu triangles, "
           "%llu pixels, %llu errors, %llu bad formats, %llu stray vertices, %llu nested begins, %llu stale texels\n", gpu_stats.frames,
           (unsigned long long)gpu_stats.dwords_total, gpu_stats.frames ? (double)gpu_stats.dwords_total / gpu_stats.frames : 0,
           (unsigned long long)nvf_stats.methods, (unsigned long long)nvf_stats.prims,
           (unsigned long long)nvf_stats.triangles, (unsigned long long)nvf_stats.pixels,
           (unsigned long long)nvf_stats.errors, (unsigned long long)nvf_stats.bad_format,
           (unsigned long long)nvf_stats.stray_vertices, (unsigned long long)nvf_stats.nested_begin,
           (unsigned long long)nvf_stats.stale_reads);
#endif
    for (int gs = 0; gs < 4; gs++) {
        if (!per_state[gs].frames)
            continue;
        double avg = (double)per_state[gs].dwords / per_state[gs].frames;
        printf("host:   %-12s %6llu frames, %8.0f dwords a frame on average (max %llu): link-limited %5.1f fps at "
               "450K dwords/s, %5.1f fps at 1M/s\n", state_name(gs), (unsigned long long)per_state[gs].frames, avg,
               (unsigned long long)per_state[gs].max, avg ? 450000.0 / avg : 0, avg ? 1e6 / avg : 0);
    }
}

// ---------------------------------------------------------------- main

int main(int argc, char **argv)
{
    const char *wad = NULL;
    int dargc = 1;
    char *dargv[64] = {"doom"};
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--wad") && i + 1 < argc)
            wad = argv[++i];
        else if (!strcmp(a, "--zone") && i + 1 < argc)
            zone_kb = atoi(argv[++i]);
        else if (!strcmp(a, "--zone2") && i + 1 < argc)
            zone2_kb = atoi(argv[++i]);
        else if (!strcmp(a, "--tzone") && i + 1 < argc)
            tzone_kb = atoi(argv[++i]);
        else if (!strcmp(a, "--tzone2") && i + 1 < argc)
            tzone2_kb = atoi(argv[++i]);
        else if (!strcmp(a, "--frames") && i + 1 < argc)
            frames_max = atoi(argv[++i]);
        else if (!strcmp(a, "--out") && i + 1 < argc)
            outdir = argv[++i];
        else if (!strcmp(a, "--mode") && i + 1 < argc)
            dg_video_mode = atoi(argv[++i]);
        else if (!strcmp(a, "--dump-image") && i + 1 < argc)
            dump_image = argv[++i];
        else if (!strcmp(a, "--csv") && i + 1 < argc)
            csv = fopen(argv[++i], "w");
        else if (!strcmp(a, "--shot") && i + 1 < argc) {
            for (char *s = strtok(argv[++i], ","); s && nshots < MAX_SHOTS; s = strtok(NULL, ","))
                shots[nshots++] = atoi(s);
        } else if (!strcmp(a, "--key") && i + 1 < argc && nkeys < MAX_KEYS) {
            char buf[64], name[32];
            snprintf(buf, sizeof buf, "%s", argv[++i]);
            int f, len;
            if (sscanf(buf, "%d:%31[^:]:%d", &f, name, &len) != 3) {
                fprintf(stderr, "--key FRAME:KEY:FRAMES\n");
                return 2;
            }
            keys[nkeys++] = (keyev_t){f, key_code(name), len};
        } else if (!strcmp(a, "--")) {
            while (++i < argc && dargc < 63)
                dargv[dargc++] = argv[i];
        } else {
            fprintf(stderr, "unknown argument %s (see the comment at the top of host_main.c)\n", a);
            return 2;
        }
    }
    if (!wad) {
        fprintf(stderr, "--wad PATH is required\n");
        return 2;
    }
    if (csv)
        fprintf(csv, "frame,state,demo,dwords,runs\n");
    load_wad(wad);
    doomgeneric_Create(dargc, dargv);
    while (frame_no < frames_max)
        doomgeneric_Tick();
    report();
    if (csv)
        fclose(csv);
    return 0;
}
