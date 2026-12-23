// Android port, frame generation: Lichii's optical-flow interpolation
// (OpticalFlowFrameGen). A 5-level luma pyramid, coarse-to-fine block matching
// and bilateral interpolation, all as compute dispatches in the present
// thread's frame-generation submission. The images and workgroup layouts follow
// Lichii's implementation; the luma and motion images are RGBA16F so the
// device needs no storage-image extension.
#include "gfx_framegen_internal.h"

#include <string.h>

#include "fl_downsample_comp.spv.h"
#include "fl_interp_comp.spv.h"
#include "fl_search_comp.spv.h"

#define FG_FLOW_TILE 16u
#define FG_FLOW_COARSE_RADIUS 6

typedef struct { int32_t width, height, is_color; } flow_down_push;
typedef struct { int32_t width, height, radius, has_coarse, subpixel; } flow_search_push;
typedef struct { float inv_w, inv_h, w, h, blend, flow_scale; } flow_interp_push;

static VkExtent2D half_extent(VkExtent2D e) {
    return (VkExtent2D){(e.width + 1) / 2, (e.height + 1) / 2};
}

static uint32_t groups(uint32_t n) { return (n + FG_FLOW_TILE - 1) / FG_FLOW_TILE; }

static int make_sampler(VkSampler *out) {
    VkSamplerCreateInfo si = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
    };
    return vkCreateSampler(V.dev, &si, NULL, out) == VK_SUCCESS;
}

static void update_image(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                         VkSampler sampler, VkImageView view) {
    VkDescriptorImageInfo info = {sampler, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = type,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(V.dev, 1, &write, 0, NULL);
}

static int make_images(fg_flow *f, fg_common *common) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!fg_make_image(&f->current, common->internal_fmt, common->extent, usage)) return 0;
    if (!fg_make_image(&f->history, common->internal_fmt, common->extent, usage)) return 0;
    VkExtent2D e = common->extent;
    for (unsigned l = 0; l < FG_FLOW_LEVELS; l++) {
        e = half_extent(e);
        f->levels[l].extent = e;
        if (!fg_make_image(&f->levels[l].luma[0], VK_FORMAT_R16G16B16A16_SFLOAT, e, usage)) return 0;
        if (!fg_make_image(&f->levels[l].luma[1], VK_FORMAT_R16G16B16A16_SFLOAT, e, usage)) return 0;
        if (!fg_make_image(&f->levels[l].motion, VK_FORMAT_R16G16B16A16_SFLOAT, e, usage)) return 0;
    }
    return 1;
}

static int make_pipelines(fg_flow *f) {
    const VkDescriptorType down_types[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    const VkDescriptorType search_types[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    const VkDescriptorType interp_types[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    if (!fg_compute_pipeline(fl_downsample_comp_spv,
                             (uint32_t)(sizeof fl_downsample_comp_spv / sizeof *fl_downsample_comp_spv),
                             down_types, 2, sizeof(flow_down_push), &f->down_dsl, &f->down_pl,
                             &f->down_pipe)) return 0;
    if (!fg_compute_pipeline(fl_search_comp_spv,
                             (uint32_t)(sizeof fl_search_comp_spv / sizeof *fl_search_comp_spv),
                             search_types, 4, sizeof(flow_search_push), &f->search_dsl,
                             &f->search_pl, &f->search_pipe)) return 0;
    if (!fg_compute_pipeline(fl_interp_comp_spv,
                             (uint32_t)(sizeof fl_interp_comp_spv / sizeof *fl_interp_comp_spv),
                             interp_types, 4, sizeof(flow_interp_push), &f->interp_dsl, &f->interp_pl,
                             &f->interp_pipe)) return 0;
    return 1;
}

static int make_descriptors(fg_flow *f, fg_common *common) {
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32},
    };
    VkDescriptorPoolCreateInfo pi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 32,
        .poolSizeCount = 2,
        .pPoolSizes = sizes,
    };
    if (vkCreateDescriptorPool(V.dev, &pi, NULL, &f->pool)) return 0;
    for (unsigned parity = 0; parity < 2; parity++) {
        for (unsigned l = 0; l < FG_FLOW_LEVELS; l++) {
            VkDescriptorSet *down = &f->down[parity][l];
            VkDescriptorSet *search = &f->search[parity][l];
            *down = fg_alloc_set(f->pool, f->down_dsl);
            *search = fg_alloc_set(f->pool, f->search_dsl);
            if (!*down || !*search) return 0;
            update_image(*down, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                         l == 0 ? f->current.view : f->levels[l - 1].luma[parity].view);
            update_image(*down, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                         f->levels[l].luma[parity].view);
            update_image(*search, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                         f->levels[l].luma[parity].view);
            update_image(*search, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                         f->levels[l].luma[parity ^ 1].view);
            update_image(*search, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                         l + 1 < FG_FLOW_LEVELS ? f->levels[l + 1].motion.view
                                                : f->levels[0].motion.view);
            update_image(*search, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                         f->levels[l].motion.view);
        }
    }
    for (unsigned i = 0; i < FG_MAX_GENERATIONS; i++) {
        f->interp[i] = fg_alloc_set(f->pool, f->interp_dsl);
        if (!f->interp[i]) return 0;
        update_image(f->interp[i], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                     f->current.view);
        update_image(f->interp[i], 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                     f->history.view);
        update_image(f->interp[i], 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, f->linear,
                     f->levels[0].motion.view);
        update_image(f->interp[i], 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                     common->out[i].view);
    }
    return 1;
}

int fg_flow_configure(fg_flow *f, fg_common *common) {
    if (!V.has_storage_write) {
        VKLOG("[RED] frame generation: optical flow needs shaderStorageImageWriteWithoutFormat");
        return 0;
    }
    memset(f, 0, sizeof *f);
    f->common = common;
    if (!make_sampler(&f->linear) || !make_images(f, common) || !make_pipelines(f) ||
        !make_descriptors(f, common)) return 0;   // the caller destroys after the setup submission
    return 1;
}

void fg_flow_destroy(fg_flow *f) {
    if (f->down_pipe) vkDestroyPipeline(V.dev, f->down_pipe, NULL);
    if (f->search_pipe) vkDestroyPipeline(V.dev, f->search_pipe, NULL);
    if (f->interp_pipe) vkDestroyPipeline(V.dev, f->interp_pipe, NULL);
    if (f->down_pl) vkDestroyPipelineLayout(V.dev, f->down_pl, NULL);
    if (f->search_pl) vkDestroyPipelineLayout(V.dev, f->search_pl, NULL);
    if (f->interp_pl) vkDestroyPipelineLayout(V.dev, f->interp_pl, NULL);
    if (f->down_dsl) vkDestroyDescriptorSetLayout(V.dev, f->down_dsl, NULL);
    if (f->search_dsl) vkDestroyDescriptorSetLayout(V.dev, f->search_dsl, NULL);
    if (f->interp_dsl) vkDestroyDescriptorSetLayout(V.dev, f->interp_dsl, NULL);
    if (f->pool) vkDestroyDescriptorPool(V.dev, f->pool, NULL);
    if (f->linear) vkDestroySampler(V.dev, f->linear, NULL);
    fg_drop_image(&f->current);
    fg_drop_image(&f->history);
    for (unsigned l = 0; l < FG_FLOW_LEVELS; l++) {
        fg_drop_image(&f->levels[l].luma[0]);
        fg_drop_image(&f->levels[l].luma[1]);
        fg_drop_image(&f->levels[l].motion);
    }
    memset(f, 0, sizeof *f);
}

static void record_flow(fg_flow *f, VkCommandBuffer cb, unsigned parity, int search) {
    fg_compute_barrier(cb);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f->down_pipe);
    for (unsigned l = 0; l < FG_FLOW_LEVELS; l++) {
        const VkExtent2D e = f->levels[l].extent;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f->down_pl, 0, 1,
                                &f->down[parity][l], 0, NULL);
        const flow_down_push push = {(int32_t)e.width, (int32_t)e.height, l == 0 ? 1 : 0};
        vkCmdPushConstants(cb, f->down_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(cb, groups(e.width), groups(e.height), 1);
        fg_compute_barrier(cb);
    }
    if (!search) return;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f->search_pipe);
    for (unsigned l = FG_FLOW_LEVELS; l-- > 0;) {
        const VkExtent2D e = f->levels[l].extent;
        const int coarsest = l + 1 == FG_FLOW_LEVELS;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f->search_pl, 0, 1,
                                &f->search[parity][l], 0, NULL);
        const flow_search_push push = {
            (int32_t)e.width, (int32_t)e.height,
            coarsest ? FG_FLOW_COARSE_RADIUS : 1, coarsest ? 0 : 1, l == 0 ? 1 : 0,
        };
        vkCmdPushConstants(cb, f->search_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(cb, groups(e.width), groups(e.height), 1);
        fg_compute_barrier(cb);
    }
}

static void record_generate(fg_flow *f, fg_common *common, VkCommandBuffer cb, int generations) {
    if (generations <= 0) return;
    const float w = (float)common->extent.width, h = (float)common->extent.height;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f->interp_pipe);
    for (int i = 0; i < generations; i++) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f->interp_pl, 0, 1,
                                &f->interp[i], 0, NULL);
        const flow_interp_push push = {
            1.0f / w, 1.0f / h, w, h, (float)(i + 1) / (float)(generations + 1), 1.0f,
        };
        vkCmdPushConstants(cb, f->interp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(cb, groups(common->extent.width), groups(common->extent.height), 1);
        fg_compute_barrier(cb);
    }
}

void fg_flow_record(fg_flow *f, fg_common *common, VkCommandBuffer cb, VkImage source,
                    int source_srgb, uint32_t frame_index, int generations) {
    (void)frame_index;
    const uint32_t parity = f->parity;
    f->parity ^= 1;
    if (!f->has_history) {
        fg_copy_source(cb, source, f->current.img, source_srgb, common->extent);
        fg_copy_source(cb, f->current.img, f->history.img, 0, common->extent);
        record_flow(f, cb, parity, 0);
        f->has_history = 1;
        f->flow_valid = 0;
        f->frame_count = 1;
        return;
    }
    fg_copy_source(cb, f->current.img, f->history.img, 0, common->extent);
    fg_copy_source(cb, source, f->current.img, source_srgb, common->extent);
    record_flow(f, cb, parity, 1);
    f->flow_valid = 1;
    f->frame_count++;
    record_generate(f, common, cb, generations);
}

vkimg_t *fg_flow_current(fg_flow *f, fg_common *common) {
    fg_wrap_present(&f->current_im, &f->current, common);
    return &f->current_im;
}
