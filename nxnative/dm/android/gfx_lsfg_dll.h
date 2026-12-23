// Android port, LSFG frame generation: reads the native SPIR-V shaders out of a
// Lossless.dll's PE resource section (RCDATA), as Lichii's lossless_dll.cpp and
// lsfg_translate.cpp do. Native shaders are stored under shader id + 49 for
// 16-bit floats and id + 98 for 32-bit floats; the resource's binding
// decorations are renumbered into the descriptor layout Lichee's passes build.
#pragma once

#include <stdint.h>

typedef enum {
    FG_LSFG_OK = 0,
    FG_LSFG_NOT_FOUND,
    FG_LSFG_READ,
    FG_LSFG_BAD_PE,
    FG_LSFG_MISSING,
    FG_LSFG_BAD_SPIRV,
} fg_lsfg_status;

typedef struct {
    uint32_t id;
    uint32_t *spirv;
    uint32_t words;
} fg_lsfg_shader;

typedef struct {
    fg_lsfg_shader modules[25];
    int count;
} fg_lsfg_shaders;

// fp16: read the native fp16 shaders (id + 49), else the fp32 ones (id + 98).
fg_lsfg_status fg_lsfg_load_dll(const char *path, int fp16, fg_lsfg_shaders *out);
void fg_lsfg_free_shaders(fg_lsfg_shaders *shaders);
const uint32_t *fg_lsfg_shader_spirv(const fg_lsfg_shaders *shaders, uint32_t id,
                                     uint32_t *words);

// Exposed for the host test: renumber the binding decorations of a SPIR-V module.
// The returned words are malloc'd; NULL when blob is not a SPIR-V module.
uint32_t *fg_lsfg_adopt_spirv(const uint8_t *blob, uint32_t size, uint32_t *words_out);
