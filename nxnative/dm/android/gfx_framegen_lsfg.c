// Android port, frame generation: LSFG's shader chain (Lichii's lsfg_chain.cpp,
// lsfg_mipmaps.cpp, lsfg_alpha.cpp, lsfg_beta.cpp, lsfg_gamma.cpp,
// lsfg_delta.cpp and lsfg_generate.cpp). The native SPIR-V shaders come from a
// Lossless.dll (gfx_lsfg_dll.c). The descriptor bindings and pass order follow
// Lichii; all internal images stay in GENERAL and a compute memory barrier
// between dispatches replaces Lichii's per-image barriers.
#include "gfx_framegen_internal.h"
#include "gfx_lsfg_dll.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define LSFG_HISTORY_SLOTS 3u
#define LSFG_MIP_LEVELS 7u
#define LSFG_ALPHA_STAGES 4u
#define LSFG_BETA_STAGES 5u
#define LSFG_BETA_OUTPUTS 6u
#define LSFG_GAMMA_STAGES 5u
#define LSFG_DELTA_STAGES 10u
#define LSFG_DELTA_INSTANCES 3u
#define LSFG_GENERATION_SLOTS 6u
#define LSFG_MAX_OUTPUTS 3u
#define LSFG_FIRST_DELTA_LEVEL 4u
#define LSFG_FLOW_FORMAT VK_FORMAT_R8_UNORM
#define LSFG_MOTION_FORMAT VK_FORMAT_R16G16B16A16_SFLOAT
#define LSFG_DEFAULT_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define LSFG_UBO_SIZE 48u
#define LSFG_UBO_DEFAULT 0
#define LSFG_UBO_BETA 1
#define LSFG_UBO_SLOT(s, f) (2 + (s) * 3 + (f))

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    uint32_t bindings;
} lsfg_pass;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
} lsfg_ubo;

typedef struct { float timestamp; uint32_t first_iter, first_iter_s; } lsfg_ubo_key;

struct fg_lsfg {
    fg_common *common;
    float flow_scale;
    fg_lsfg_shaders shaders;
    int fp16;
    lsfg_pass mip_pass;
    lsfg_pass alpha_pass[LSFG_ALPHA_STAGES];
    lsfg_pass beta_pass[LSFG_BETA_STAGES];
    lsfg_pass gamma_pass[LSFG_GAMMA_STAGES];
    lsfg_pass delta_pass[LSFG_DELTA_STAGES];
    lsfg_pass gen_pass;
    VkSampler sampler, border_sampler, edge_sampler;
    VkDescriptorPool pool;
    lsfg_ubo ubo[2 + LSFG_GENERATION_SLOTS * 3];
    VkBuffer slot_ubo[LSFG_GENERATION_SLOTS][3];
    VkBuffer default_ubo, beta_ubo;

    fg_img frames[2];
    fg_img mip[LSFG_MIP_LEVELS];
    fg_img alpha_t1[LSFG_MIP_LEVELS], alpha_t2[LSFG_MIP_LEVELS];
    fg_img alpha_t3[LSFG_MIP_LEVELS][2], alpha_out[LSFG_MIP_LEVELS][LSFG_HISTORY_SLOTS][2];
    fg_img beta_t1[3], beta_t2[3], beta_out[LSFG_BETA_OUTPUTS];
    fg_img gamma_t1[LSFG_MIP_LEVELS][3], gamma_t2[LSFG_MIP_LEVELS][2];
    fg_img gamma_out[LSFG_MIP_LEVELS];
    fg_img delta_t1[LSFG_DELTA_INSTANCES][3], delta_t2[LSFG_DELTA_INSTANCES][2];
    fg_img delta_out1[LSFG_DELTA_INSTANCES], delta_out2[LSFG_DELTA_INSTANCES];

    VkDescriptorSet mip_set[2];
    VkDescriptorSet alpha_set[LSFG_MIP_LEVELS][3], alpha_last[LSFG_MIP_LEVELS][LSFG_HISTORY_SLOTS];
    VkDescriptorSet beta_first[LSFG_HISTORY_SLOTS], beta_set[LSFG_BETA_STAGES - 1];
    VkDescriptorSet gamma_first[LSFG_MIP_LEVELS][LSFG_GENERATION_SLOTS][LSFG_HISTORY_SLOTS];
    VkDescriptorSet gamma_set[LSFG_MIP_LEVELS][LSFG_GENERATION_SLOTS][LSFG_GAMMA_STAGES - 1];
    VkDescriptorSet delta_first[LSFG_DELTA_INSTANCES][LSFG_GENERATION_SLOTS][LSFG_HISTORY_SLOTS];
    VkDescriptorSet delta_mid[LSFG_DELTA_INSTANCES][LSFG_GENERATION_SLOTS][4];
    VkDescriptorSet delta_sixth[LSFG_DELTA_INSTANCES][LSFG_GENERATION_SLOTS][LSFG_HISTORY_SLOTS];
    VkDescriptorSet delta_tail[LSFG_DELTA_INSTANCES][LSFG_GENERATION_SLOTS][4];
    VkDescriptorSet gen_set[LSFG_GENERATION_SLOTS][LSFG_MAX_OUTPUTS][2];
    uint32_t frame_count;
    uint32_t last_input;
    vkimg_t current_im;
};

// The descriptor binding types of every shader (Lichii's LsfgPass constructor).
static const VkDescriptorType T_MIP[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_A0[] = {VK_DESCRIPTOR_TYPE_SAMPLER,
                                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
static const VkDescriptorType T_A2[] = {VK_DESCRIPTOR_TYPE_SAMPLER,
                                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
static const VkDescriptorType T_A3[] = {VK_DESCRIPTOR_TYPE_SAMPLER,
                                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
static const VkDescriptorType T_B0[] = {
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_B1[] = {
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_B4[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_G0[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_G1[] = {
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_G2[] = {
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_G4[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_D5[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_D6[] = {VK_DESCRIPTOR_TYPE_SAMPLER,
                                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
static const VkDescriptorType T_D9[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};
static const VkDescriptorType T_GEN[] = {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
};

static const uint32_t ALPHA_IDS[LSFG_ALPHA_STAGES] = {290, 291, 292, 293};
static const uint32_t BETA_IDS[LSFG_BETA_STAGES] = {298, 299, 300, 301, 302};
static const uint32_t GAMMA_IDS[LSFG_GAMMA_STAGES] = {280, 282, 283, 284, 285};
static const uint32_t DELTA_IDS[LSFG_DELTA_STAGES] = {280, 286, 287, 288, 289, 281,
                                                      294, 295, 296, 297};

static VkExtent2D shrink(VkExtent2D e, unsigned n) {
    return (VkExtent2D){(e.width >> n) ? (e.width >> n) : 1u, (e.height >> n) ? (e.height >> n) : 1u};
}
static VkExtent2D halve(VkExtent2D e) {
    return (VkExtent2D){(e.width + 1) / 2, (e.height + 1) / 2};
}
static size_t generation_slot(size_t count, size_t generation) {
    return (count - 1) * count / 2 + generation;
}
static size_t slot_count(size_t slot) {
    size_t count = 1;
    while (generation_slot(count + 1, 0) <= slot) count++;
    return count;
}
static float slot_timestamp(size_t slot) {
    const size_t count = slot_count(slot);
    return (float)(slot - generation_slot(count, 0) + 1) / (float)(count + 1);
}

static int make_image(fg_img *image, VkFormat fmt, VkExtent2D extent) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!extent.width) extent.width = 1;
    if (!extent.height) extent.height = 1;
    return fg_make_image(image, fmt, extent, usage);
}

static int make_pass(lsfg_pass *pass, fg_lsfg *l, uint32_t id, const VkDescriptorType *types,
                     uint32_t ntypes) {
    uint32_t nwords = 0;
    const uint32_t *spv = fg_lsfg_shader_spirv(&l->shaders, id, &nwords);
    if (!spv) return 0;
    pass->bindings = ntypes;
    return fg_compute_pipeline(spv, nwords, types, ntypes, 0, &pass->dsl, &pass->pl, &pass->pipe);
}

// ---- descriptor writer, in the order Lichii's LsfgDescriptorWriter adds them ----

typedef struct { VkDescriptorSet set; uint32_t binding; } fg_dw;

static void dw_image(fg_dw *w, VkDescriptorType type, VkSampler sampler, VkImageView view) {
    VkDescriptorImageInfo info = {
        .sampler = sampler,
        .imageView = view,
        .imageLayout = view ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = w->set,
        .dstBinding = w->binding++,
        .descriptorCount = 1,
        .descriptorType = type,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(V.dev, 1, &write, 0, NULL);
}
static void dw_ubo(fg_dw *w, VkBuffer buffer) {
    VkDescriptorBufferInfo info = {buffer, 0, LSFG_UBO_SIZE};
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = w->set,
        .dstBinding = w->binding++,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo = &info,
    };
    vkUpdateDescriptorSets(V.dev, 1, &write, 0, NULL);
}
static void dw_sampler(fg_dw *w, VkSampler sampler) {
    dw_image(w, VK_DESCRIPTOR_TYPE_SAMPLER, sampler, VK_NULL_HANDLE);
}
static void dw_sampled(fg_dw *w, VkImageView view) {
    dw_image(w, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE, view);
}
static void dw_storage(fg_dw *w, VkImageView view) {
    dw_image(w, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, view);
}
static int dw_done(fg_dw *w, const lsfg_pass *pass, const char *what) {
    if (w->binding == pass->bindings) return 1;
    VKLOG("[RED] LSFG pass %s wrote %u bindings, its layout has %u", what, w->binding,
          pass->bindings);
    return 0;
}

static int create_samplers(fg_lsfg *l) {
    struct { VkSampler *out; VkSamplerAddressMode mode; VkCompareOp compare; VkBorderColor border; } s[3] = {
        {&l->sampler, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_COMPARE_OP_NEVER,
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK},
        {&l->border_sampler, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_COMPARE_OP_NEVER,
         VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE},
        {&l->edge_sampler, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_COMPARE_OP_ALWAYS,
         VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK},
    };
    for (int i = 0; i < 3; i++) {
        VkSamplerCreateInfo si = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = s[i].mode,
            .addressModeV = s[i].mode,
            .addressModeW = s[i].mode,
            .compareOp = s[i].compare,
            .minLod = 0.0f,
            .maxLod = VK_LOD_CLAMP_NONE,
            .borderColor = s[i].border,
        };
        if (vkCreateSampler(V.dev, &si, NULL, s[i].out)) return 0;
    }
    return 1;
}

static int create_ubos(fg_lsfg *l) {
    for (unsigned i = 0; i < 2 + LSFG_GENERATION_SLOTS * 3; i++) {
        l->ubo[i].buf = VK_NULL_HANDLE;
        l->ubo[i].mem = VK_NULL_HANDLE;
        l->ubo[i].map = NULL;
    }
    for (unsigned s = 0; s < LSFG_GENERATION_SLOTS; s++) {
        for (unsigned f = 0; f < 3; f++) l->slot_ubo[s][f] = VK_NULL_HANDLE;
    }
    l->default_ubo = l->beta_ubo = VK_NULL_HANDLE;
    struct { unsigned index; float timestamp; unsigned first, first_s; } keys[2 + LSFG_GENERATION_SLOTS * 3];
    keys[0] = (typeof(keys[0])){LSFG_UBO_DEFAULT, 0.0f, 0, 0};
    keys[1] = (typeof(keys[0])){LSFG_UBO_BETA, 0.5f, 0, 0};
    for (unsigned s = 0; s < LSFG_GENERATION_SLOTS; s++) {
        const float ts = slot_timestamp(s);
        keys[LSFG_UBO_SLOT(s, 0)] = (typeof(keys[0])){LSFG_UBO_SLOT(s, 0), ts, 0, 0};
        keys[LSFG_UBO_SLOT(s, 1)] = (typeof(keys[0])){LSFG_UBO_SLOT(s, 1), ts, 1, 0};
        keys[LSFG_UBO_SLOT(s, 2)] = (typeof(keys[0])){LSFG_UBO_SLOT(s, 2), ts, 0, 1};
    }
    struct {
        uint32_t input_offset[2];
        uint32_t first_iter, first_iter_s, advanced_color_kind, hdr_support;
        float resolution_inv_scale, timestamp, ui_threshold;
        uint32_t padding[3];
    } constants;
    _Static_assert(sizeof constants == LSFG_UBO_SIZE, "LSFG constants");
    for (unsigned i = 0; i < 2 + LSFG_GENERATION_SLOTS * 3; i++) {
        lsfg_ubo *u = &l->ubo[i];
        VkBufferCreateInfo bi = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = LSFG_UBO_SIZE,
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateBuffer(V.dev, &bi, NULL, &u->buf)) return 0;
        VkMemoryRequirements rq;
        vkGetBufferMemoryRequirements(V.dev, u->buf, &rq);
        VkMemoryAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = rq.size,
            .memoryTypeIndex = vk_mem_type(rq.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                           0),
        };
        if (ai.memoryTypeIndex == UINT32_MAX) return 0;
        if (vkAllocateMemory(V.dev, &ai, NULL, &u->mem) ||
            vkBindBufferMemory(V.dev, u->buf, u->mem, 0) ||
            vkMapMemory(V.dev, u->mem, 0, LSFG_UBO_SIZE, 0, &u->map)) return 0;
        memset(&constants, 0, sizeof constants);
        constants.first_iter = keys[i].first;
        constants.first_iter_s = keys[i].first_s;
        constants.resolution_inv_scale = 1.0f / l->flow_scale;
        constants.timestamp = keys[i].timestamp;
        constants.ui_threshold = 0.5f;
        memcpy(u->map, &constants, sizeof constants);
        VkMappedMemoryRange range = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, u->mem, 0,
                                     VK_WHOLE_SIZE};
        vkFlushMappedMemoryRanges(V.dev, 1, &range);
    }
    for (unsigned s = 0; s < LSFG_GENERATION_SLOTS; s++)
        for (unsigned f = 0; f < 3; f++)
            l->slot_ubo[s][f] = l->ubo[LSFG_UBO_SLOT(s, f)].buf;
    l->default_ubo = l->ubo[LSFG_UBO_DEFAULT].buf;
    l->beta_ubo = l->ubo[LSFG_UBO_BETA].buf;
    return 1;
}

static int create_images(fg_lsfg *l) {
    fg_common *c = l->common;
    const VkExtent2D input = c->extent;
    if (!make_image(&l->frames[0], c->internal_fmt, input) ||
        !make_image(&l->frames[1], c->internal_fmt, input))
        return 0;
    const VkExtent2D flow = {
        (uint32_t)((float)input.width * l->flow_scale) ? (uint32_t)((float)input.width * l->flow_scale) : 1u,
        (uint32_t)((float)input.height * l->flow_scale) ? (uint32_t)((float)input.height * l->flow_scale) : 1u,
    };
    for (unsigned i = 0; i < LSFG_MIP_LEVELS; i++)
        if (!make_image(&l->mip[i], LSFG_FLOW_FORMAT, shrink(flow, i))) return 0;
    for (unsigned level = 0; level < LSFG_MIP_LEVELS; level++) {
        const VkExtent2D half = halve(l->mip[level].extent);
        const VkExtent2D quarter = halve(half);
        if (!make_image(&l->alpha_t1[level], LSFG_DEFAULT_FORMAT, half) ||
            !make_image(&l->alpha_t2[level], LSFG_DEFAULT_FORMAT, half))
            return 0;
        for (unsigned i = 0; i < 2; i++)
            if (!make_image(&l->alpha_t3[level][i], LSFG_DEFAULT_FORMAT, quarter)) return 0;
        for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++)
            for (unsigned i = 0; i < 2; i++)
                if (!make_image(&l->alpha_out[level][h][i], LSFG_DEFAULT_FORMAT, quarter))
                    return 0;
    }
    const VkExtent2D beta_extent = l->alpha_out[0][0][0].extent;
    for (unsigned i = 0; i < 3; i++)
        if (!make_image(&l->beta_t1[i], LSFG_DEFAULT_FORMAT, beta_extent) ||
            !make_image(&l->beta_t2[i], LSFG_DEFAULT_FORMAT, beta_extent))
            return 0;
    for (unsigned i = 0; i < LSFG_BETA_OUTPUTS; i++)
        if (!make_image(&l->beta_out[i], LSFG_FLOW_FORMAT, shrink(beta_extent, i))) return 0;
    for (unsigned i = 0; i < LSFG_MIP_LEVELS; i++) {
        const unsigned level = LSFG_MIP_LEVELS - 1 - i;
        const VkExtent2D e = l->alpha_out[level][0][0].extent;
        for (unsigned k = 0; k < 3; k++)
            if (!make_image(&l->gamma_t1[i][k], LSFG_DEFAULT_FORMAT, e)) return 0;
        for (unsigned k = 0; k < 2; k++)
            if (!make_image(&l->gamma_t2[i][k], LSFG_DEFAULT_FORMAT, e)) return 0;
        if (!make_image(&l->gamma_out[i], LSFG_MOTION_FORMAT, e)) return 0;
    }
    for (unsigned idx = 0; idx < LSFG_DELTA_INSTANCES; idx++) {
        const unsigned i = idx + LSFG_FIRST_DELTA_LEVEL;
        const VkExtent2D e = l->alpha_out[LSFG_MIP_LEVELS - 1 - i][0][0].extent;
        for (unsigned k = 0; k < 3; k++)
            if (!make_image(&l->delta_t1[idx][k], LSFG_DEFAULT_FORMAT, e)) return 0;
        for (unsigned k = 0; k < 2; k++)
            if (!make_image(&l->delta_t2[idx][k], LSFG_DEFAULT_FORMAT, e)) return 0;
        if (!make_image(&l->delta_out1[idx], LSFG_MOTION_FORMAT, e) ||
            !make_image(&l->delta_out2[idx], LSFG_MOTION_FORMAT, e))
            return 0;
    }
    return 1;
}

static int create_passes(fg_lsfg *l) {
    if (!make_pass(&l->mip_pass, l, 255, T_MIP, sizeof T_MIP / sizeof *T_MIP)) return 0;
    for (unsigned i = 0; i < LSFG_ALPHA_STAGES; i++) {
        const VkDescriptorType *t = i == 0 || i == 1 ? T_A0 : i == 2 ? T_A2 : T_A3;
        const uint32_t n = i == 0 || i == 1 ? 3u : i == 2 ? 4u : 5u;
        if (!make_pass(&l->alpha_pass[i], l, ALPHA_IDS[i], t, n)) return 0;
    }
    for (unsigned i = 0; i < LSFG_BETA_STAGES; i++) {
        const VkDescriptorType *t = i == 0 ? T_B0 : i == 4 ? T_B4 : T_B1;
        const uint32_t n = i == 0 ? 9u : i == 4 ? 10u : 5u;
        if (!make_pass(&l->beta_pass[i], l, BETA_IDS[i], t, n)) return 0;
    }
    for (unsigned i = 0; i < LSFG_GAMMA_STAGES; i++) {
        const VkDescriptorType *t = i == 0 ? T_G0 : i == 1 ? T_G1 : i == 4 ? T_G4 : T_G2;
        const uint32_t n = i == 0 ? 11u : i == 1 ? 6u : i == 4 ? 8u : 5u;
        if (!make_pass(&l->gamma_pass[i], l, GAMMA_IDS[i], t, n)) return 0;
    }
    for (unsigned i = 0; i < LSFG_DELTA_STAGES; i++) {
        const VkDescriptorType *t = i == 0 ? T_G0 : i == 1 ? T_G1 : i == 4 ? T_G4 :
                                    i == 5 ? T_D5 : i == 6 || i == 7 || i == 8 ? T_D6 :
                                    i == 9 ? T_D9 : T_G2;
        const uint32_t n = i == 0 ? 11u : i == 1 ? 6u : i == 4 ? 8u : i == 5 ? 10u :
                           i == 6 || i == 7 || i == 8 ? 3u : i == 9 ? 6u : 5u;
        if (!make_pass(&l->delta_pass[i], l, DELTA_IDS[i], t, n)) return 0;
    }
    return make_pass(&l->gen_pass, l, 256, T_GEN, sizeof T_GEN / sizeof *T_GEN);
}

static VkDescriptorSet alloc_set(fg_lsfg *l, lsfg_pass *p) {
    return fg_alloc_set(l->pool, p->dsl);
}

static int create_descriptors(fg_lsfg *l) {
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 4096},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4096},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4096},
    };
    VkDescriptorPoolCreateInfo pi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 768,
        .poolSizeCount = sizeof sizes / sizeof *sizes,
        .pPoolSizes = sizes,
    };
    if (vkCreateDescriptorPool(V.dev, &pi, NULL, &l->pool)) return 0;

    // Mipmaps: two parity sets.
    for (unsigned p = 0; p < 2; p++) {
        VkDescriptorSet set = l->mip_set[p] = alloc_set(l, &l->mip_pass);
        if (!set) return 0;
        fg_dw w = {set, 0};
        dw_ubo(&w, l->default_ubo);
        dw_sampler(&w, l->sampler);
        dw_sampled(&w, l->frames[p].view);
        for (unsigned i = 0; i < LSFG_MIP_LEVELS; i++) dw_storage(&w, l->mip[i].view);
        if (!dw_done(&w, &l->mip_pass, "mipmaps")) return 0;
    }
    // Alpha: stages 0..2 shared over levels, stage 3 per history slot.
    for (unsigned level = 0; level < LSFG_MIP_LEVELS; level++) {
        for (unsigned stage = 0; stage < 3; stage++) {
            VkDescriptorSet set = l->alpha_set[level][stage] = alloc_set(l, &l->alpha_pass[stage]);
            if (!set) return 0;
            fg_dw w = {set, 0};
            dw_sampler(&w, l->sampler);
            if (stage == 0) {
                dw_sampled(&w, l->mip[level].view);
                dw_storage(&w, l->alpha_t1[level].view);
            } else if (stage == 1) {
                dw_sampled(&w, l->alpha_t1[level].view);
                dw_storage(&w, l->alpha_t2[level].view);
            } else {
                dw_sampled(&w, l->alpha_t2[level].view);
                dw_storage(&w, l->alpha_t3[level][0].view);
                dw_storage(&w, l->alpha_t3[level][1].view);
            }
            if (!dw_done(&w, &l->alpha_pass[stage], "alpha")) return 0;
        }
        for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++) {
            VkDescriptorSet set = l->alpha_last[level][h] = alloc_set(l, &l->alpha_pass[3]);
            if (!set) return 0;
            fg_dw w = {set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->alpha_t3[level][0].view);
            dw_sampled(&w, l->alpha_t3[level][1].view);
            dw_storage(&w, l->alpha_out[level][h][0].view);
            dw_storage(&w, l->alpha_out[level][h][1].view);
            if (!dw_done(&w, &l->alpha_pass[3], "alpha3")) return 0;
        }
    }
    // Beta: first stage per history slot, then four stages.
    for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++) {
        VkDescriptorSet set = l->beta_first[h] = alloc_set(l, &l->beta_pass[0]);
        if (!set) return 0;
        fg_dw w = {set, 0};
        dw_sampler(&w, l->border_sampler);
        dw_sampled(&w, l->alpha_out[0][(h + 1) % 3][0].view);
        dw_sampled(&w, l->alpha_out[0][(h + 1) % 3][1].view);
        dw_sampled(&w, l->alpha_out[0][(h + 2) % 3][0].view);
        dw_sampled(&w, l->alpha_out[0][(h + 2) % 3][1].view);
        dw_sampled(&w, l->alpha_out[0][h][0].view);
        dw_sampled(&w, l->alpha_out[0][h][1].view);
        dw_storage(&w, l->beta_t1[0].view);
        dw_storage(&w, l->beta_t1[1].view);
        if (!dw_done(&w, &l->beta_pass[0], "beta0")) return 0;
    }
    for (unsigned stage = 1; stage < LSFG_BETA_STAGES; stage++) {
        VkDescriptorSet set = l->beta_set[stage - 1] = alloc_set(l, &l->beta_pass[stage]);
        if (!set) return 0;
        fg_dw w = {set, 0};
        if (stage == 4) dw_ubo(&w, l->beta_ubo);
        dw_sampler(&w, l->sampler);
        if (stage == 1) {
            dw_sampled(&w, l->beta_t1[0].view);
            dw_sampled(&w, l->beta_t1[1].view);
            dw_storage(&w, l->beta_t2[0].view);
            dw_storage(&w, l->beta_t2[1].view);
        } else if (stage == 2) {
            dw_sampled(&w, l->beta_t2[0].view);
            dw_sampled(&w, l->beta_t2[1].view);
            dw_storage(&w, l->beta_t1[0].view);
            dw_storage(&w, l->beta_t1[1].view);
        } else if (stage == 3) {
            dw_sampled(&w, l->beta_t1[0].view);
            dw_sampled(&w, l->beta_t1[1].view);
            dw_storage(&w, l->beta_t2[0].view);
            dw_storage(&w, l->beta_t2[1].view);
        } else {
            dw_sampled(&w, l->beta_t2[0].view);
            dw_sampled(&w, l->beta_t2[1].view);
            for (unsigned i = 0; i < LSFG_BETA_OUTPUTS; i++) dw_storage(&w, l->beta_out[i].view);
        }
        if (!dw_done(&w, &l->beta_pass[stage], "beta")) return 0;
    }
    // Gamma: every generation slot and history slot, with the chain's own previous image.
    for (unsigned slot = 0; slot < LSFG_GENERATION_SLOTS; slot++) {
        for (unsigned i = 0; i < LSFG_MIP_LEVELS; i++) {
            const unsigned level = LSFG_MIP_LEVELS - 1 - i;
            const VkImageView previous = i ? l->gamma_out[i - 1].view : VK_NULL_HANDLE;
            for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++) {
                VkDescriptorSet set = l->gamma_first[i][slot][h] = alloc_set(l, &l->gamma_pass[0]);
                if (!set) return 0;
                fg_dw w = {set, 0};
                dw_ubo(&w, l->slot_ubo[slot][i ? 0 : 1]);
                dw_sampler(&w, l->border_sampler);
                dw_sampler(&w, l->edge_sampler);
                dw_sampled(&w, l->alpha_out[level][(h + 2) % 3][0].view);
                dw_sampled(&w, l->alpha_out[level][(h + 2) % 3][1].view);
                dw_sampled(&w, l->alpha_out[level][h][0].view);
                dw_sampled(&w, l->alpha_out[level][h][1].view);
                dw_sampled(&w, previous);
                dw_storage(&w, l->gamma_t1[i][0].view);
                dw_storage(&w, l->gamma_t1[i][1].view);
                dw_storage(&w, l->gamma_t1[i][2].view);
                if (!dw_done(&w, &l->gamma_pass[0], "gamma0")) return 0;
            }
            VkDescriptorSet set = l->gamma_set[i][slot][0] = alloc_set(l, &l->gamma_pass[1]);
            if (!set) return 0;
            fg_dw w = {set, 0};
            dw_sampler(&w, l->sampler);
            for (unsigned k = 0; k < 3; k++) dw_sampled(&w, l->gamma_t1[i][k].view);
            dw_storage(&w, l->gamma_t2[i][0].view);
            dw_storage(&w, l->gamma_t2[i][1].view);
            if (!dw_done(&w, &l->gamma_pass[1], "gamma1")) return 0;
            set = l->gamma_set[i][slot][1] = alloc_set(l, &l->gamma_pass[2]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->gamma_t2[i][0].view);
            dw_sampled(&w, l->gamma_t2[i][1].view);
            dw_storage(&w, l->gamma_t1[i][0].view);
            dw_storage(&w, l->gamma_t1[i][1].view);
            if (!dw_done(&w, &l->gamma_pass[2], "gamma2")) return 0;
            set = l->gamma_set[i][slot][2] = alloc_set(l, &l->gamma_pass[3]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->gamma_t1[i][0].view);
            dw_sampled(&w, l->gamma_t1[i][1].view);
            dw_storage(&w, l->gamma_t2[i][0].view);
            dw_storage(&w, l->gamma_t2[i][1].view);
            if (!dw_done(&w, &l->gamma_pass[3], "gamma3")) return 0;
            set = l->gamma_set[i][slot][3] = alloc_set(l, &l->gamma_pass[4]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_ubo(&w, l->slot_ubo[slot][0]);
            dw_sampler(&w, l->sampler);
            dw_sampler(&w, l->edge_sampler);
            dw_sampled(&w, l->gamma_t2[i][0].view);
            dw_sampled(&w, l->gamma_t2[i][1].view);
            dw_sampled(&w, previous);
            dw_sampled(&w, l->beta_out[level > LSFG_BETA_OUTPUTS - 1 ? LSFG_BETA_OUTPUTS - 1 : level].view);
            dw_storage(&w, l->gamma_out[i].view);
            if (!dw_done(&w, &l->gamma_pass[4], "gamma4")) return 0;
        }
    }
    // Delta: three instances (levels 4..6).
    for (unsigned slot = 0; slot < LSFG_GENERATION_SLOTS; slot++) {
        for (unsigned idx = 0; idx < LSFG_DELTA_INSTANCES; idx++) {
            const unsigned i = idx + LSFG_FIRST_DELTA_LEVEL;
            const unsigned level = LSFG_MIP_LEVELS - 1 - i;
            const VkImageView previous_gamma = idx ? l->gamma_out[i - 1].view : VK_NULL_HANDLE;
            const VkImageView previous1 = idx ? l->delta_out1[idx - 1].view : VK_NULL_HANDLE;
            const VkImageView previous2 = idx ? l->delta_out2[idx - 1].view : VK_NULL_HANDLE;
            const VkBuffer first_ubo = l->slot_ubo[slot][idx ? 0 : 2];
            for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++) {
                VkDescriptorSet set = l->delta_first[idx][slot][h] = alloc_set(l, &l->delta_pass[0]);
                if (!set) return 0;
                fg_dw w = {set, 0};
                dw_ubo(&w, first_ubo);
                dw_sampler(&w, l->border_sampler);
                dw_sampler(&w, l->edge_sampler);
                dw_sampled(&w, l->alpha_out[level][(h + 2) % 3][0].view);
                dw_sampled(&w, l->alpha_out[level][(h + 2) % 3][1].view);
                dw_sampled(&w, l->alpha_out[level][h][0].view);
                dw_sampled(&w, l->alpha_out[level][h][1].view);
                dw_sampled(&w, previous_gamma);
                dw_storage(&w, l->delta_t1[idx][0].view);
                dw_storage(&w, l->delta_t1[idx][1].view);
                dw_storage(&w, l->delta_t1[idx][2].view);
                if (!dw_done(&w, &l->delta_pass[0], "delta0")) return 0;
            }
            VkDescriptorSet set = l->delta_mid[idx][slot][0] = alloc_set(l, &l->delta_pass[1]);
            if (!set) return 0;
            fg_dw w = {set, 0};
            dw_sampler(&w, l->sampler);
            for (unsigned k = 0; k < 3; k++) dw_sampled(&w, l->delta_t1[idx][k].view);
            dw_storage(&w, l->delta_t2[idx][0].view);
            dw_storage(&w, l->delta_t2[idx][1].view);
            if (!dw_done(&w, &l->delta_pass[1], "delta1")) return 0;
            set = l->delta_mid[idx][slot][1] = alloc_set(l, &l->delta_pass[2]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->delta_t2[idx][0].view);
            dw_sampled(&w, l->delta_t2[idx][1].view);
            dw_storage(&w, l->delta_t1[idx][0].view);
            dw_storage(&w, l->delta_t1[idx][1].view);
            if (!dw_done(&w, &l->delta_pass[2], "delta2")) return 0;
            set = l->delta_mid[idx][slot][2] = alloc_set(l, &l->delta_pass[3]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->delta_t1[idx][0].view);
            dw_sampled(&w, l->delta_t1[idx][1].view);
            dw_storage(&w, l->delta_t2[idx][0].view);
            dw_storage(&w, l->delta_t2[idx][1].view);
            if (!dw_done(&w, &l->delta_pass[3], "delta3")) return 0;
            set = l->delta_mid[idx][slot][3] = alloc_set(l, &l->delta_pass[4]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_ubo(&w, l->slot_ubo[slot][0]);
            dw_sampler(&w, l->sampler);
            dw_sampler(&w, l->edge_sampler);
            dw_sampled(&w, l->delta_t2[idx][0].view);
            dw_sampled(&w, l->delta_t2[idx][1].view);
            dw_sampled(&w, previous_gamma);
            dw_sampled(&w, l->beta_out[level].view);
            dw_storage(&w, l->delta_out1[idx].view);
            if (!dw_done(&w, &l->delta_pass[4], "delta4")) return 0;
            for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++) {
                set = l->delta_sixth[idx][slot][h] = alloc_set(l, &l->delta_pass[5]);
                if (!set) return 0;
                w = (fg_dw){set, 0};
                dw_ubo(&w, first_ubo);
                dw_sampler(&w, l->border_sampler);
                dw_sampler(&w, l->edge_sampler);
                dw_sampled(&w, l->alpha_out[level][(h + 2) % 3][0].view);
                dw_sampled(&w, l->alpha_out[level][(h + 2) % 3][1].view);
                dw_sampled(&w, l->alpha_out[level][h][0].view);
                dw_sampled(&w, l->alpha_out[level][h][1].view);
                dw_sampled(&w, previous_gamma);
                dw_sampled(&w, previous1);
                dw_storage(&w, l->delta_t2[idx][0].view);
                if (!dw_done(&w, &l->delta_pass[5], "delta5")) return 0;
            }
            set = l->delta_tail[idx][slot][0] = alloc_set(l, &l->delta_pass[6]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->delta_t2[idx][0].view);
            dw_storage(&w, l->delta_t1[idx][0].view);
            if (!dw_done(&w, &l->delta_pass[6], "delta6")) return 0;
            set = l->delta_tail[idx][slot][1] = alloc_set(l, &l->delta_pass[7]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->delta_t1[idx][0].view);
            dw_storage(&w, l->delta_t2[idx][0].view);
            if (!dw_done(&w, &l->delta_pass[7], "delta7")) return 0;
            set = l->delta_tail[idx][slot][2] = alloc_set(l, &l->delta_pass[8]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_sampler(&w, l->sampler);
            dw_sampled(&w, l->delta_t2[idx][0].view);
            dw_storage(&w, l->delta_t1[idx][0].view);
            if (!dw_done(&w, &l->delta_pass[8], "delta8")) return 0;
            set = l->delta_tail[idx][slot][3] = alloc_set(l, &l->delta_pass[9]);
            if (!set) return 0;
            w = (fg_dw){set, 0};
            dw_ubo(&w, l->slot_ubo[slot][0]);
            dw_sampler(&w, l->sampler);
            dw_sampler(&w, l->edge_sampler);
            dw_sampled(&w, l->delta_t1[idx][0].view);
            dw_sampled(&w, previous2);
            dw_storage(&w, l->delta_out2[idx].view);
            if (!dw_done(&w, &l->delta_pass[9], "delta9")) return 0;
        }
    }
    // Generate: every generation slot, target and frame parity.
    for (unsigned slot = 0; slot < LSFG_GENERATION_SLOTS; slot++) {
        for (unsigned target = 0; target < LSFG_MAX_OUTPUTS; target++) {
            for (unsigned parity = 0; parity < 2; parity++) {
                VkDescriptorSet set = l->gen_set[slot][target][parity] = alloc_set(l, &l->gen_pass);
                if (!set) return 0;
                fg_dw w = {set, 0};
                dw_ubo(&w, l->slot_ubo[slot][0]);
                dw_sampler(&w, l->sampler);
                dw_sampler(&w, l->edge_sampler);
                dw_sampled(&w, l->frames[1 - parity].view);
                dw_sampled(&w, l->frames[parity].view);
                dw_sampled(&w, l->gamma_out[LSFG_MIP_LEVELS - 1].view);
                dw_sampled(&w, l->delta_out1[LSFG_DELTA_INSTANCES - 1].view);
                dw_sampled(&w, l->delta_out2[LSFG_DELTA_INSTANCES - 1].view);
                dw_storage(&w, l->common->out[target].view);
                if (!dw_done(&w, &l->gen_pass, "generate")) return 0;
            }
        }
    }
    return 1;
}

static void destroy_pass(lsfg_pass *pass) {
    if (pass->pipe) vkDestroyPipeline(V.dev, pass->pipe, NULL);
    if (pass->pl) vkDestroyPipelineLayout(V.dev, pass->pl, NULL);
    if (pass->dsl) vkDestroyDescriptorSetLayout(V.dev, pass->dsl, NULL);
    memset(pass, 0, sizeof *pass);
}

static unsigned groups(unsigned n, unsigned shift) { return (n + (1u << shift) - 1) >> shift; }

static void dispatch(lsfg_pass *pass, VkDescriptorSet set, VkCommandBuffer cb, VkExtent2D extent,
                     unsigned shift) {
    fg_compute_barrier(cb);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass->pl, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cb, groups(extent.width, shift), groups(extent.height, shift), 1);
}

static void dispatch_shared(fg_lsfg *l, VkCommandBuffer cb, uint32_t count) {
    const VkExtent2D flow = l->mip[0].extent;
    dispatch(&l->mip_pass, l->mip_set[count & 1], cb, flow, 6);
    const uint32_t history = count % LSFG_HISTORY_SLOTS;
    for (unsigned stage = 0; stage < LSFG_ALPHA_STAGES; stage++) {
        for (unsigned level = 0; level < LSFG_MIP_LEVELS; level++) {
            const VkDescriptorSet set =
                stage < 3 ? l->alpha_set[level][stage] : l->alpha_last[level][history];
            const VkExtent2D e = stage < 2 ? l->alpha_t1[level].extent : l->alpha_t3[level][0].extent;
            dispatch(&l->alpha_pass[stage], set, cb, e, 3);
        }
    }
    const VkExtent2D beta_extent = l->beta_t1[0].extent;
    for (unsigned stage = 0; stage < LSFG_BETA_STAGES; stage++) {
        const VkDescriptorSet set = stage == 0 ? l->beta_first[history] : l->beta_set[stage - 1];
        dispatch(&l->beta_pass[stage], set, cb, beta_extent, stage == 4 ? 5 : 3);
    }
}

static void dispatch_generation(fg_lsfg *l, VkCommandBuffer cb, uint32_t count, int generations) {
    for (int g = 0; g < generations; g++) {
        const size_t slot = generation_slot((size_t)generations, (size_t)g);
        for (unsigned i = 0; i < LSFG_MIP_LEVELS; i++) {
            const VkExtent2D e = l->gamma_t1[i][0].extent;
            const uint32_t history = count % LSFG_HISTORY_SLOTS;
            dispatch(&l->gamma_pass[0], l->gamma_first[i][slot][history], cb, e, 3);
            for (unsigned stage = 1; stage < LSFG_GAMMA_STAGES; stage++)
                dispatch(&l->gamma_pass[stage], l->gamma_set[i][slot][stage - 1], cb, e, 3);
            if (i >= LSFG_FIRST_DELTA_LEVEL) {
                const unsigned idx = i - LSFG_FIRST_DELTA_LEVEL;
                const VkExtent2D de = l->delta_t1[idx][0].extent;
                dispatch(&l->delta_pass[0], l->delta_first[idx][slot][history], cb, de, 3);
                for (unsigned stage = 1; stage < 5; stage++)
                    dispatch(&l->delta_pass[stage], l->delta_mid[idx][slot][stage - 1], cb, de, 3);
                dispatch(&l->delta_pass[5], l->delta_sixth[idx][slot][history], cb, de, 3);
                for (unsigned stage = 6; stage < LSFG_DELTA_STAGES; stage++)
                    dispatch(&l->delta_pass[stage], l->delta_tail[idx][slot][stage - 6], cb, de, 3);
            }
        }
        dispatch(&l->gen_pass, l->gen_set[slot][g][count & 1], cb, l->common->extent, 4);
    }
}

static const char *status_text(fg_lsfg_status st) {
    switch (st) {
    case FG_LSFG_OK: return "ok";
    case FG_LSFG_NOT_FOUND: return "no such file";
    case FG_LSFG_READ: return "cannot read";
    case FG_LSFG_BAD_PE: return "not a PE image";
    case FG_LSFG_MISSING: return "no native LSFG shaders (the 3.2.2 Lossless.dll has the 32-bit ones)";
    case FG_LSFG_BAD_SPIRV: return "a shader is not SPIR-V";
    }
    return "unknown";
}

int fg_lsfg_create(fg_lsfg **out, fg_common *common, float flow_scale, const char *dll_path,
                   int fp16_supported) {
    if (!out) return 0;
    *out = NULL;
    if (!dll_path || !*dll_path) return 0;
    if (!V.has_vmm || !V.has_robust2) {
        VKLOG("[RED] frame generation: LSFG needs the Vulkan memory model and null descriptors (memory model %s, null descriptors %s)",
              V.has_vmm ? "yes" : "no", V.has_robust2 ? "yes" : "no");
        return 0;
    }
    fg_lsfg *l = calloc(1, sizeof *l);
    if (!l) return 0;
    *out = l;
    l->common = common;
    l->flow_scale = flow_scale;
    fg_lsfg_status st = fg_lsfg_load_dll(dll_path, fp16_supported, &l->shaders);
    if (st != FG_LSFG_OK && fp16_supported) {
        st = fg_lsfg_load_dll(dll_path, 0, &l->shaders);
        fp16_supported = 0;
    }
    if (st != FG_LSFG_OK) {
        VKLOG("[RED] frame generation: LSFG could not start from %s: %s", dll_path, status_text(st));
        return 0;   // the caller destroys the partial chain after the setup submission
    }
    l->fp16 = fp16_supported;
    VKLOG("[fg] LSFG shaders loaded: %d modules (%s)", l->shaders.count,
          l->fp16 ? "fp16" : "fp32");
    if (!create_images(l) || !create_samplers(l) || !create_ubos(l) || !create_passes(l) ||
        !create_descriptors(l)) {
        VKLOG("[RED] frame generation: LSFG resource creation failed");
        return 0;   // the caller destroys the partial chain after the setup submission
    }
    *out = l;
    return 1;
}

void fg_lsfg_destroy(fg_lsfg *l) {
    if (!l) return;
    destroy_pass(&l->mip_pass);
    for (unsigned i = 0; i < LSFG_ALPHA_STAGES; i++) destroy_pass(&l->alpha_pass[i]);
    for (unsigned i = 0; i < LSFG_BETA_STAGES; i++) destroy_pass(&l->beta_pass[i]);
    for (unsigned i = 0; i < LSFG_GAMMA_STAGES; i++) destroy_pass(&l->gamma_pass[i]);
    for (unsigned i = 0; i < LSFG_DELTA_STAGES; i++) destroy_pass(&l->delta_pass[i]);
    destroy_pass(&l->gen_pass);
    if (l->pool) vkDestroyDescriptorPool(V.dev, l->pool, NULL);
    if (l->sampler) vkDestroySampler(V.dev, l->sampler, NULL);
    if (l->border_sampler) vkDestroySampler(V.dev, l->border_sampler, NULL);
    if (l->edge_sampler) vkDestroySampler(V.dev, l->edge_sampler, NULL);
    for (unsigned i = 0; i < 2 + LSFG_GENERATION_SLOTS * 3; i++) {
        if (l->ubo[i].map) vkUnmapMemory(V.dev, l->ubo[i].mem);
        if (l->ubo[i].buf) vkDestroyBuffer(V.dev, l->ubo[i].buf, NULL);
        if (l->ubo[i].mem) vkFreeMemory(V.dev, l->ubo[i].mem, NULL);
    }
    for (unsigned i = 0; i < 2; i++) fg_drop_image(&l->frames[i]);
    for (unsigned i = 0; i < LSFG_MIP_LEVELS; i++) {
        fg_drop_image(&l->mip[i]);
        fg_drop_image(&l->alpha_t1[i]);
        fg_drop_image(&l->alpha_t2[i]);
        for (unsigned k = 0; k < 2; k++) fg_drop_image(&l->alpha_t3[i][k]);
        for (unsigned h = 0; h < LSFG_HISTORY_SLOTS; h++)
            for (unsigned k = 0; k < 2; k++) fg_drop_image(&l->alpha_out[i][h][k]);
        for (unsigned k = 0; k < 3; k++) fg_drop_image(&l->gamma_t1[i][k]);
        for (unsigned k = 0; k < 2; k++) fg_drop_image(&l->gamma_t2[i][k]);
        fg_drop_image(&l->gamma_out[i]);
    }
    for (unsigned i = 0; i < 3; i++) {
        fg_drop_image(&l->beta_t1[i]);
        fg_drop_image(&l->beta_t2[i]);
    }
    for (unsigned i = 0; i < LSFG_BETA_OUTPUTS; i++) fg_drop_image(&l->beta_out[i]);
    for (unsigned i = 0; i < LSFG_DELTA_INSTANCES; i++) {
        for (unsigned k = 0; k < 3; k++) fg_drop_image(&l->delta_t1[i][k]);
        for (unsigned k = 0; k < 2; k++) fg_drop_image(&l->delta_t2[i][k]);
        fg_drop_image(&l->delta_out1[i]);
        fg_drop_image(&l->delta_out2[i]);
    }
    fg_lsfg_free_shaders(&l->shaders);
    free(l);
}

void fg_lsfg_record(fg_lsfg *l, fg_common *common, VkCommandBuffer cb, VkImage source,
                    int source_srgb, uint32_t frame_index, int generations, int shared) {
    (void)frame_index;
    const uint32_t count = l->frame_count++;
    const uint32_t parity = count & 1;
    fg_copy_source(cb, source, l->frames[parity].img, source_srgb, common->extent);
    fg_compute_barrier(cb);
    if (shared) {
        dispatch_shared(l, cb, count);
        if (generations > 0) dispatch_generation(l, cb, count, generations);
    }
    l->last_input = parity;
}

vkimg_t *fg_lsfg_current(fg_lsfg *l, fg_common *common) {
    fg_wrap_present(&l->current_im, &l->frames[l->last_input], common);
    return &l->current_im;
}
