// Android port, LSFG frame generation: Lossless.dll PE resource reader and
// SPIR-V binding renumbering, ported from Lichii's
// src/video_core/frame_gen/lossless_dll.cpp and lsfg_translate.cpp.
#include "gfx_lsfg_dll.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LSFG_FP16_OFFSET 49u
#define LSFG_FP32_OFFSET 98u
#define LSFG_PERFORMANCE_FIRST 280u
#define LSFG_PERFORMANCE_LAST 302u
#define LSFG_MIPMAPS_ID 255u
#define LSFG_GENERATE_ID 256u

typedef struct { uint32_t virtual_address, virtual_size, raw_address, raw_size; } pe_section;
typedef struct { uint32_t id; const uint8_t *data; uint32_t size; } rc_entry;

typedef struct {
    uint8_t *file;
    size_t size;
    pe_section sections[96];
    uint32_t section_count;
    rc_entry *entries;
    uint32_t entry_count, entry_cap;
} pe_image;

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (uint16_t)p[1] << 8); }
static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static int in_range(const pe_image *im, size_t off, size_t n) {
    return off <= im->size && n <= im->size - off;
}
static int rva_to_file(const pe_image *im, uint32_t rva, size_t *out) {
    for (uint32_t i = 0; i < im->section_count; i++) {
        const pe_section *s = &im->sections[i];
        const uint32_t span = s->virtual_size > s->raw_size ? s->virtual_size : s->raw_size;
        if (!span || rva < s->virtual_address) continue;
        const uint32_t rel = rva - s->virtual_address;
        if (rel >= span) continue;
        const size_t off = (size_t)s->raw_address + rel;
        if (!in_range(im, off, 1)) return 0;
        *out = off;
        return 1;
    }
    return 0;
}
static int add_entry(pe_image *im, uint32_t id, const uint8_t *data, uint32_t size) {
    if (im->entry_count == im->entry_cap) {
        const uint32_t cap = im->entry_cap ? im->entry_cap * 2 : 64;
        rc_entry *n = realloc(im->entries, (size_t)cap * sizeof *n);
        if (!n) return 0;
        im->entries = n;
        im->entry_cap = cap;
    }
    im->entries[im->entry_count++] = (rc_entry){id, data, size};
    return 1;
}
// One resource directory: up to 1024 entries of (id, offset, flags).
typedef struct { uint16_t named, ids; } dir_head;
static int read_dir_head(const pe_image *im, size_t off, dir_head *h) {
    if (!in_range(im, off, 16)) return 0;
    h->named = rd16(im->file + off + 12);
    h->ids = rd16(im->file + off + 14);
    return 1;
}
static int read_dir_entry(const pe_image *im, size_t dir, uint32_t i, uint32_t *id,
                          uint32_t *off, int *is_dir) {
    const size_t at = dir + 16 + (size_t)i * 8;
    if (!in_range(im, at, 8)) return 0;
    const uint32_t name = rd32(im->file + at), data = rd32(im->file + at + 4);
    *id = name & 0x7fffffffu;
    *off = data & 0x7fffffffu;
    *is_dir = (data >> 31) != 0;
    return 1;
}
static int collect_rcdata(pe_image *im, size_t root) {
    dir_head types;
    if (!read_dir_head(im, root, &types)) return 0;
    const uint32_t nt = (uint32_t)types.named + types.ids;
    for (uint32_t ti = 0; ti < nt && ti < 256; ti++) {
        uint32_t type_id, type_off; int type_dir;
        if (!read_dir_entry(im, root, ti, &type_id, &type_off, &type_dir)) return 0;
        if (!type_dir || type_id != 10) continue;   // RT_RCDATA
        const size_t names_dir = root + type_off;
        dir_head names;
        if (!read_dir_head(im, names_dir, &names)) continue;
        const uint32_t nn = (uint32_t)names.named + names.ids;
        for (uint32_t ni = 0; ni < nn && ni < 1024; ni++) {
            uint32_t name_id, name_off; int name_dir;
            if (!read_dir_entry(im, names_dir, ni, &name_id, &name_off, &name_dir)) return 0;
            if (!name_dir) continue;
            const size_t langs_dir = root + name_off;
            dir_head langs;
            if (!read_dir_head(im, langs_dir, &langs)) continue;
            const uint32_t nl = (uint32_t)langs.named + langs.ids;
            for (uint32_t li = 0; li < nl && li < 64; li++) {
                uint32_t lang_id, lang_off; int lang_dir;
                if (!read_dir_entry(im, langs_dir, li, &lang_id, &lang_off, &lang_dir)) return 0;
                if (lang_dir) continue;
                const size_t leaf = root + lang_off;
                if (!in_range(im, leaf, 8)) return 0;
                const uint32_t data_rva = rd32(im->file + leaf), data_size = rd32(im->file + leaf + 4);
                size_t data_off;
                if (!data_size || !rva_to_file(im, data_rva, &data_off)) continue;
                if (!in_range(im, data_off, data_size)) continue;
                if (!add_entry(im, name_id, im->file + data_off, data_size)) return 0;
                break;
            }
        }
    }
    return 1;
}

static const uint8_t *find_entry(const pe_image *im, uint32_t id, uint32_t *size) {
    for (uint32_t i = 0; i < im->entry_count; i++)
        if (im->entries[i].id == id) { *size = im->entries[i].size; return im->entries[i].data; }
    return NULL;
}

// Lichii's lsfg_translate.cpp: descriptor bindings are renumbered in (set, binding)
// order, because the passes bind them in the order their writer emits them.
uint32_t *fg_lsfg_adopt_spirv(const uint8_t *blob, uint32_t size, uint32_t *words_out) {
    if (!blob || size < 20 || (size & 3) || rd32(blob) != 0x07230203u) return NULL;
    const uint32_t n = size / 4;
    uint32_t *words = malloc((size_t)n * sizeof *words);
    if (!words) return NULL;
    memcpy(words, blob, size);
    struct slot { uint32_t target, set, binding, at; };
    struct set { uint32_t id, set; };
    struct slot *slots = NULL;
    struct set *sets = NULL;
    size_t nslots = 0, capslots = 0, nsets = 0, capsets = 0;
    size_t at = 5;
    while (at + 1 <= n) {
        const uint32_t len = words[at] >> 16, op = words[at] & 0xffffu;
        if (!len || at + len > n) { free(slots); free(sets); free(words); return NULL; }
        if (op == 54) break;   // OpFunction: declarations end
        if (op == 71 && len >= 4) {   // OpDecorate
            const uint32_t target = words[at + 1], decoration = words[at + 2], value = words[at + 3];
            if (decoration == 34) {   // DescriptorSet
                if (nsets == capsets) {
                    const size_t cap = capsets ? capsets * 2 : 16;
                    struct set *p = realloc(sets, cap * sizeof *p);
                    if (!p) { free(slots); free(sets); free(words); return NULL; }
                    sets = p; capsets = cap;
                }
                sets[nsets++] = (struct set){target, value};
            } else if (decoration == 33) {   // Binding
                if (nslots == capslots) {
                    const size_t cap = capslots ? capslots * 2 : 16;
                    struct slot *p = realloc(slots, cap * sizeof *p);
                    if (!p) { free(slots); free(sets); free(words); return NULL; }
                    slots = p; capslots = cap;
                }
                slots[nslots++] = (struct slot){target, 0, value, at + 3};
            }
        }
        at += len;
    }
    for (size_t i = 0; i < nslots; i++) {
        for (size_t j = 0; j < nsets; j++) {
            if (sets[j].id == slots[i].target) { slots[i].set = sets[j].set; break; }
        }
    }
    // Stable insertion sort by (set, binding).
    for (size_t i = 1; i < nslots; i++) {
        const struct slot key = slots[i];
        size_t j = i;
        while (j > 0 && (slots[j - 1].set > key.set ||
                         (slots[j - 1].set == key.set && slots[j - 1].binding > key.binding))) {
            slots[j] = slots[j - 1];
            j--;
        }
        slots[j] = key;
    }
    for (size_t i = 0; i < nslots; i++) words[slots[i].at] = (uint32_t)i;
    free(slots);
    free(sets);
    if (words_out) *words_out = n;
    return words;
}

void fg_lsfg_free_shaders(fg_lsfg_shaders *shaders) {
    if (!shaders) return;
    for (int i = 0; i < shaders->count; i++) free(shaders->modules[i].spirv);
    memset(shaders, 0, sizeof *shaders);
}

const uint32_t *fg_lsfg_shader_spirv(const fg_lsfg_shaders *shaders, uint32_t id,
                                     uint32_t *words) {
    for (int i = 0; i < shaders->count; i++)
        if (shaders->modules[i].id == id) {
            if (words) *words = shaders->modules[i].words;
            return shaders->modules[i].spirv;
        }
    return NULL;
}

fg_lsfg_status fg_lsfg_load_dll(const char *path, int fp16, fg_lsfg_shaders *out) {
    memset(out, 0, sizeof *out);
    FILE *f = fopen(path, "rb");
    if (!f) return FG_LSFG_NOT_FOUND;
    if (fseek(f, 0, SEEK_END) || ftell(f) <= 0) { fclose(f); return FG_LSFG_READ; }
    const long len = ftell(f);
    if (fseek(f, 0, SEEK_SET)) { fclose(f); return FG_LSFG_READ; }
    pe_image im;
    memset(&im, 0, sizeof im);
    im.size = (size_t)len;
    im.file = malloc(im.size);
    if (!im.file) { fclose(f); return FG_LSFG_READ; }
    if (fread(im.file, 1, im.size, f) != im.size) { fclose(f); free(im.file); return FG_LSFG_READ; }
    fclose(f);
    fg_lsfg_status status = FG_LSFG_BAD_PE;
    if (im.size >= 0x40 && rd16(im.file) == 0x5A4Du) {
        const uint32_t pe = rd32(im.file + 0x3C);
        if (in_range(&im, pe, 24) && rd32(im.file + pe) == 0x00004550u) {
            const size_t opt = (size_t)pe + 4 + 20;
            if (in_range(&im, opt, 2)) {
                const uint16_t magic = rd16(im.file + opt);
                const size_t dd = opt + (magic == 0x10Bu ? 96u : magic == 0x20Bu ? 112u : 0u);
                if (dd && in_range(&im, dd + 16, 8)) {
                    const uint32_t sections = rd16(im.file + pe + 4 + 2);
                    const uint32_t opt_size = rd16(im.file + pe + 4 + 16);
                    const size_t table = (size_t)pe + 4 + 20 + opt_size;
                    im.section_count = sections < 96 ? sections : 96;
                    int ok = 1;
                    for (uint32_t i = 0; i < im.section_count && ok; i++) {
                        const size_t s = table + (size_t)i * 40;
                        if (!in_range(&im, s, 40)) { ok = 0; break; }
                        im.sections[i].virtual_size = rd32(im.file + s + 8);
                        im.sections[i].virtual_address = rd32(im.file + s + 12);
                        im.sections[i].raw_size = rd32(im.file + s + 16);
                        im.sections[i].raw_address = rd32(im.file + s + 20);
                    }
                    const uint32_t rsrc_rva = rd32(im.file + dd + 16);
                    size_t root;
                    if (ok && rsrc_rva && rva_to_file(&im, rsrc_rva, &root) &&
                        collect_rcdata(&im, root))
                        status = FG_LSFG_MISSING;
                }
            }
        }
    }
    if (status == FG_LSFG_MISSING) {
        // The 25 ids Lichii's PerformanceShader list uses: 255, 256, 280..302.
        const uint32_t ids[25] = {255, 256, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289,
                                  290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302};
        const uint32_t offset = fp16 ? LSFG_FP16_OFFSET : LSFG_FP32_OFFSET;
        int ok = 1, missing = 0;
        for (int i = 0; i < 25 && ok; i++) {
            uint32_t size = 0;
            const uint8_t *blob = find_entry(&im, ids[i] + offset, &size);
            if (!blob) { missing = 1; ok = 0; break; }
            uint32_t words = 0;
            uint32_t *spirv = fg_lsfg_adopt_spirv(blob, size, &words);
            if (!spirv) { ok = 0; break; }
            out->modules[out->count++] = (fg_lsfg_shader){ids[i], spirv, words};
        }
        if (!ok) {
            fg_lsfg_free_shaders(out);
            status = missing ? FG_LSFG_MISSING : FG_LSFG_BAD_SPIRV;
        } else {
            status = FG_LSFG_OK;
        }
    }
    free(im.entries);
    free(im.file);
    return status;
}
