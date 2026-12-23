// Android port, frame generation: common glue (settings, the pacer, the source
// copy, the single frame-generation submission and the two chains). The chains
// themselves are in gfx_framegen_flow.c (Lichii's optical flow) and
// gfx_framegen_lsfg.c (LSFG's shader chain, shaders taken from Lossless.dll).
#include "gfx_framegen_internal.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern pthread_mutex_t g_vk_queue_mu;

typedef struct {
    int enabled, type, multiplier, target, flow_scale;
    char dll[1024];
} fg_settings;

static struct {
    int have_cmd;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
    int fence_pending;
    int setup_active;
    fg_common common;
    int type;                    // 0 none, 1 optical flow, 2 LSFG
    fg_flow flow;
    fg_lsfg *lsfg;
    struct fg_pacer pacer;
    uint64_t frame_index;
    unsigned warm_streak;
    int configured;
    VkExtent2D extent;
    VkFormat internal_fmt, present_fmt;
    int pacer_mult, pacer_target;
    float flow_scale;
    int warned_refresh, warned_format, warned_lsfg, warned_failure;
    int failing;                 // creation failed for this source: not retried every frame
    int req_type;                // DM_FG_TYPE the chain was configured for
    char dll[1024];              // DM_FG_DLL the chain was configured for
    uint64_t stat_frames, stat_generations, stat_since;   // the last 600 game frames for the activity log
} g;

static int env_int(const char *name, int fallback) {
    const char *e = getenv(name);
    if (!e || !*e) return fallback;
    return atoi(e);
}

static void read_settings(fg_settings *s) {
    s->enabled = env_int("DM_FG", 0) != 0;
    s->type = env_int("DM_FG_TYPE", 0);
    s->multiplier = env_int("DM_FG_MULT", 2);
    if (s->multiplier < 2) s->multiplier = 2;
    if (s->multiplier > 4) s->multiplier = 4;
    s->target = env_int("DM_FG_TARGET", 0);
    if (s->target < 0) s->target = 0;
    if (s->target > 240) s->target = 240;
    s->flow_scale = env_int("DM_FG_FLOW", 75);
    if (s->flow_scale < 25) s->flow_scale = 25;
    if (s->flow_scale > 100) s->flow_scale = 100;
    const char *dll = getenv("DM_FG_DLL");
    if (dll && *dll) snprintf(s->dll, sizeof s->dll, "%s", dll);
    else {
        const char *root = getenv("DM_ROOT");
        snprintf(s->dll, sizeof s->dll, "%s/lossless/Lossless.dll", root && *root ? root : ".");
    }
}

static int is_srgb(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB;
}

// The chain's frame format is the source's channel order without its encoding:
// an sRGB source is read as linear through the UNORM image, and the presenter
// puts the window encoding back (present_fmt).
static int frame_formats(VkFormat source, VkFormat *internal, VkFormat *present) {
    switch (source) {
    case VK_FORMAT_R8G8B8A8_UNORM: *internal = VK_FORMAT_R8G8B8A8_UNORM; *present = source; return 1;
    case VK_FORMAT_R8G8B8A8_SRGB:  *internal = VK_FORMAT_R8G8B8A8_UNORM; *present = source; return 1;
    case VK_FORMAT_B8G8R8A8_UNORM: *internal = VK_FORMAT_B8G8R8A8_UNORM; *present = source; return 1;
    case VK_FORMAT_B8G8R8A8_SRGB:  *internal = VK_FORMAT_B8G8R8A8_UNORM; *present = source; return 1;
    default: return 0;
    }
}

// ---- common image helpers ----

void fg_image_barrier(VkCommandBuffer cb, VkImage image, VkImageLayout old_layout,
                      VkImageLayout new_layout) {
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);
}

void fg_compute_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_TRANSFER_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &b, 0, NULL, 0, NULL);
}

int fg_make_image(fg_img *image, VkFormat fmt, VkExtent2D extent, VkImageUsageFlags usage) {
    memset(image, 0, sizeof *image);
    VkImageCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(V.dev, &ci, NULL, &image->img)) return 0;
    VkMemoryRequirements rq;
    vkGetImageMemoryRequirements(V.dev, image->img, &rq);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = rq.size,
        .memoryTypeIndex = vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
    };
    if (vkAllocateMemory(V.dev, &ai, NULL, &image->mem) ||
        vkBindImageMemory(V.dev, image->img, image->mem, 0)) {
        fg_drop_image(image);
        return 0;
    }
    VkImageViewCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(V.dev, &vi, NULL, &image->view)) {
        fg_drop_image(image);
        return 0;
    }
    image->fmt = fmt;
    image->extent = extent;
    if (!g.setup_active || !g.have_cmd) {
        // Called outside a setup scope: only tests do this; the image stays UNDEFINED.
        return 1;
    }
    fg_image_barrier(g.cb, image->img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    return 1;
}

void fg_drop_image(fg_img *image) {
    if (image->view) vkDestroyImageView(V.dev, image->view, NULL);
    if (image->img) vkDestroyImage(V.dev, image->img, NULL);
    if (image->mem) vkFreeMemory(V.dev, image->mem, NULL);
    memset(image, 0, sizeof *image);
}

void fg_wrap_present(vkimg_t *w, fg_img *image, fg_common *common) {
    memset(w, 0, sizeof *w);
    w->img = image->img;
    w->fmt = common->present_fmt;
    w->w = common->extent.width;
    w->h = common->extent.height;
    w->d = w->layers = w->levels = w->samples = 1;
    w->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    w->layout = VK_IMAGE_LAYOUT_GENERAL;
    w->full = image->view;   // UNORM view: the chains' values are linear
    w->vtype = VK_IMAGE_VIEW_TYPE_2D;
}

void fg_copy_source(VkCommandBuffer cb, VkImage source, VkImage destination, int source_srgb,
                    VkExtent2D extent) {
    fg_image_barrier(cb, source, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    fg_image_barrier(cb, destination, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const VkImageSubresourceLayers layers = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    if (source_srgb) {
        // A blit from an sRGB source to a UNORM one decodes to linear (the
        // same conversion the presenter's sRGB -> UNORM blit does).
        const VkImageBlit blit = {
            .srcSubresource = layers,
            .srcOffsets = {{0, 0, 0}, {(int32_t)extent.width, (int32_t)extent.height, 1}},
            .dstSubresource = layers,
            .dstOffsets = {{0, 0, 0}, {(int32_t)extent.width, (int32_t)extent.height, 1}},
        };
        vkCmdBlitImage(cb, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    } else {
        const VkImageCopy copy = {
            .srcSubresource = layers,
            .dstSubresource = layers,
            .extent = {extent.width, extent.height, 1},
        };
        vkCmdCopyImage(cb, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    }
    fg_image_barrier(cb, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    fg_image_barrier(cb, destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL);
}

int fg_compute_pipeline(const uint32_t *spv, uint32_t nwords, const VkDescriptorType *types,
                        uint32_t ntypes, uint32_t push_size, VkDescriptorSetLayout *set_layout,
                        VkPipelineLayout *pipe_layout, VkPipeline *pipeline) {
    if (!spv || !nwords) return 0;
    VkShaderModule module = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo sm = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)nwords * 4,
        .pCode = spv,
    };
    if (vkCreateShaderModule(V.dev, &sm, NULL, &module)) return 0;
    VkDescriptorSetLayoutBinding b[64];
    if (ntypes > 64) { vkDestroyShaderModule(V.dev, module, NULL); return 0; }
    for (uint32_t i = 0; i < ntypes; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo li = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = ntypes,
        .pBindings = b,
    };
    VkResult r = vkCreateDescriptorSetLayout(V.dev, &li, NULL, set_layout);
    if (!r) {
        VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
        VkPipelineLayoutCreateInfo pl = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = set_layout,
            .pushConstantRangeCount = push_size ? 1u : 0u,
            .pPushConstantRanges = &range,
        };
        r = vkCreatePipelineLayout(V.dev, &pl, NULL, pipe_layout);
    }
    if (!r) {
        VkComputePipelineCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"},
            .layout = *pipe_layout,
        };
        r = vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, pipeline);
        vk_pipeline_cache_changed();
    }
    vkDestroyShaderModule(V.dev, module, NULL);
    return r == VK_SUCCESS;
}

VkDescriptorSet fg_alloc_set(VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    if (vkAllocateDescriptorSets(V.dev, &ai, &set)) return VK_NULL_HANDLE;
    return set;
}

// ---- command buffer, fence and the setup scope ----

static int ensure_cmd(void) {
    if (g.have_cmd) return 1;
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = V.qf,
    };
    if (vkCreateCommandPool(V.dev, &pci, NULL, &g.pool)) return 0;
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g.pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(V.dev, &ai, &g.cb)) return 0;
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(V.dev, &fi, NULL, &g.fence)) return 0;
    g.have_cmd = 1;
    return 1;
}

static int submit_cb(VkCommandBuffer cb) {
    pthread_mutex_lock(&g_vk_queue_mu);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    const VkResult r = vkQueueSubmit(V.q, 1, &si, g.fence);
    pthread_mutex_unlock(&g_vk_queue_mu);
    if (r) { VKLOG("[RED] frame generation submit failed: %d", r); return 0; }
    g.fence_pending = 1;
    return 1;
}

static int setup_begin(void) {
    if (!ensure_cmd()) return 0;
    if (g.fence_pending) {
        vkWaitForFences(V.dev, 1, &g.fence, VK_TRUE, UINT64_MAX);
        vkResetFences(V.dev, 1, &g.fence);
        g.fence_pending = 0;
    }
    vkResetCommandBuffer(g.cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkBeginCommandBuffer(g.cb, &bi)) return 0;
    g.setup_active = 1;
    return 1;
}

static int setup_end(void) {
    g.setup_active = 0;
    if (vkEndCommandBuffer(g.cb)) return 0;
    if (!submit_cb(g.cb)) return 0;
    vkWaitForFences(V.dev, 1, &g.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(V.dev, 1, &g.fence);
    g.fence_pending = 0;
    return 1;
}

static void destroy_chain(void) {
    vkDeviceWaitIdle(V.dev);   // the chain's images may still be read by a present
    if (g.type == 1) fg_flow_destroy(&g.flow);
    if (g.type == 2 && g.lsfg) { fg_lsfg_destroy(g.lsfg); g.lsfg = NULL; }
    for (int i = 0; i < FG_MAX_GENERATIONS; i++) fg_drop_image(&g.common.out[i]);
    memset(&g.common, 0, sizeof g.common);
    g.type = 0;
    g.configured = 0;
    g.failing = 0;
    g.frame_index = 0;
    g.warm_streak = 0;
    g.stat_frames = g.stat_generations = 0;
    g.stat_since = 0;
}

static int make_outputs(fg_common *c) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < FG_MAX_GENERATIONS; i++) {
        if (!fg_make_image(&c->out[i], c->internal_fmt, c->extent, usage)) return 0;
        fg_wrap_present(&c->out_im[i], &c->out[i], c);
    }
    return 1;
}

// Builds the chain for this source. Returns 0 when neither backend can run.
static int configure_chain(fg_settings *s, VkExtent2D extent, VkFormat internal_fmt,
                           VkFormat present_fmt) {
    destroy_chain();
    g.common.extent = extent;
    g.common.internal_fmt = internal_fmt;
    g.common.present_fmt = present_fmt;
    g.extent = extent;
    g.internal_fmt = internal_fmt;
    g.present_fmt = present_fmt;
    g.flow_scale = (float)s->flow_scale / 100.0f;
    g.req_type = s->type;
    snprintf(g.dll, sizeof g.dll, "%s", s->dll);

    int want_lsfg = s->type == 1;
    if (want_lsfg) {
        if (!setup_begin()) return 0;
        int ok = make_outputs(&g.common);
        if (ok) {
            ok = fg_lsfg_create(&g.lsfg, &g.common, g.flow_scale, s->dll, V.has_fp16);
            if (ok) g.type = 2;
        }
        if (!setup_end()) ok = 0;
        if (!ok) {
            if (!g.warned_lsfg) {
                g.warned_lsfg = 1;
                VKLOG("[RED] frame generation: LSFG could not start; using optical flow");
            }
            if (g.lsfg) { fg_lsfg_destroy(g.lsfg); g.lsfg = NULL; }
            for (int i = 0; i < FG_MAX_GENERATIONS; i++) fg_drop_image(&g.common.out[i]);
            memset(&g.common, 0, sizeof g.common);
            g.common.extent = extent;
            g.common.internal_fmt = internal_fmt;
            g.common.present_fmt = present_fmt;
            want_lsfg = 0;
        }
    }
    if (!want_lsfg) {
        if (!setup_begin()) return 0;
        int ok = make_outputs(&g.common);
        if (ok) {
            ok = fg_flow_configure(&g.flow, &g.common);
            if (ok) g.type = 1;
        }
        if (!setup_end()) ok = 0;
        if (!ok) {
            fg_flow_destroy(&g.flow);
            for (int i = 0; i < FG_MAX_GENERATIONS; i++) fg_drop_image(&g.common.out[i]);
            memset(&g.common, 0, sizeof g.common);
            g.configured = 0;
            g.type = 0;
            return 0;
        }
    }
    g.configured = 1;
    g.frame_index = 0;
    g.warm_streak = 0;
    fg_pacer_reset(&g.pacer);
    g.pacer_mult = s->multiplier;
    g.pacer_target = s->target;
    return 1;
}

static size_t display_slots(uint64_t refresh_ns) {
    if (!refresh_ns) {
        if (!g.warned_refresh) {
            g.warned_refresh = 1;
            VKLOG("[RED] frame generation: no display timing (VK_GOOGLE_display_timing): assuming 60 Hz; it may stop at a 60 Hz display");
        }
        refresh_ns = 16666667ull;
    }
    // The planning interval leaves out the time the game spent waiting for the present thread
    // (Lichii's TakeBlockedTime): a wait caused by this chain must not make it plan more.
    const float interval = g.pacer.planning_interval;
    if (interval <= 0.0f) return 1;
    const double slots = (double)interval / ((double)refresh_ns * 1.0e-9);
    long n = (long)floor(slots + 0.05);   // whole refreshes, with a little slack for the refresh readout (8.333 vs 8.44 ms)
    if (n < 1) n = 1;
    if (n > FG_MAX_GENERATIONS + 1) n = FG_MAX_GENERATIONS + 1;
    return (size_t)n;
}

int fg_prepare(vkimg_t *source, uint64_t now_ns, double period, uint64_t blocked_ns,
               uint64_t guest_interval_ns, uint64_t refresh_ns, fg_prepared *out) {
    memset(out, 0, sizeof *out);
    fg_settings s;
    read_settings(&s);
    if (!s.enabled) {
        if (g.type || g.configured || g.failing) { destroy_chain(); VKLOG("[fg] frame generation off"); }
        return 0;
    }
    if (!source || !source->img || source->samples != 1 || source->layers != 1 || source->levels != 1 ||
        source->d != 1 || !source->w || !source->h) {
        if (!g.warned_format) { g.warned_format = 1; VKLOG("[RED] frame generation: unsupported source surface"); }
        if (g.type) destroy_chain();
        return 0;
    }
    VkFormat internal_fmt, present_fmt;
    if (!frame_formats(source->fmt, &internal_fmt, &present_fmt)) {
        if (!g.warned_format) {
            g.warned_format = 1;
            VKLOG("[RED] frame generation: source format %d has no UNORM twin", source->fmt);
        }
        if (g.type) destroy_chain();
        return 0;
    }
    const VkExtent2D extent = {source->w, source->h};
    const float new_flow_scale = (float)s.flow_scale / 100.0f;
    const int changed = g.configured
                            ? (g.extent.width != extent.width || g.extent.height != extent.height ||
                               g.internal_fmt != internal_fmt || g.present_fmt != present_fmt ||
                               g.req_type != s.type || g.flow_scale != new_flow_scale ||
                               strcmp(g.dll, s.dll) != 0)
                            : (g.failing ? (g.extent.width != extent.width ||
                                            g.extent.height != extent.height ||
                                            g.internal_fmt != internal_fmt ||
                                            g.present_fmt != present_fmt || g.req_type != s.type ||
                                            g.flow_scale != new_flow_scale ||
                                            strcmp(g.dll, s.dll) != 0)
                                         : 1);
    if (changed) {
        if (!configure_chain(&s, extent, internal_fmt, present_fmt)) {
            g.failing = 1;
            if (!g.warned_failure) {
                g.warned_failure = 1;
                VKLOG("[RED] frame generation: the chain could not be created");
            }
            return 0;
        }
        VKLOG("[fg] frame generation on: %s, %ux%u, %dx, target %d FPS",
              g.type == 2 ? "LSFG" : "optical flow", extent.width, extent.height, s.multiplier, s.target);
    }
    // A setting change resets the pacer; the frame history stays valid.
    if (g.pacer_mult != s.multiplier || g.pacer_target != s.target) {
        fg_pacer_reset(&g.pacer);
        g.pacer_mult = s.multiplier;
        g.pacer_target = s.target;
        g.warm_streak = 0;
    }
    if (!ensure_cmd()) return 0;
    if (g.fence_pending) {
        vkWaitForFences(V.dev, 1, &g.fence, VK_TRUE, UINT64_MAX);
        vkResetFences(V.dev, 1, &g.fence);
        g.fence_pending = 0;
    }
    if (!guest_interval_ns && period > 0) guest_interval_ns = (uint64_t)(period * 1.0e9);
    fg_plan plan = fg_pacer_plan(&g.pacer, now_ns, FG_MAX_GENERATIONS, blocked_ns,
                                 guest_interval_ns, (size_t)(s.multiplier - 1),
                                 (float)s.target);
    size_t slots = display_slots(refresh_ns);
    const uint64_t interval_ns = guest_interval_ns ? guest_interval_ns : 16666667ull;
    if (blocked_ns > interval_ns / 2) slots = 1;
    else if (blocked_ns > interval_ns / 4 && slots > 1) slots--;
    size_t generations = fg_generations_without_waiting(plan.generations, slots);
    const int warm = plan.warm && g.frame_index + 1 >= 2;
    g.warm_streak = warm ? g.warm_streak + 1 : 0;
    if (!(warm && g.warm_streak >= 2)) generations = 0;

    vkResetCommandBuffer(g.cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkBeginCommandBuffer(g.cb, &bi)) return 0;
    vk_img_barrier_all(g.cb);
    if (source->layout != VK_IMAGE_LAYOUT_GENERAL) {
        fg_image_barrier(g.cb, source->img, source->layout, VK_IMAGE_LAYOUT_GENERAL);
    }
    const int source_srgb = is_srgb(present_fmt);
    if (g.type == 2) {
        fg_lsfg_record(g.lsfg, &g.common, g.cb, source->img, source_srgb, (uint32_t)g.frame_index,
                       (int)generations, warm);
    } else {
        fg_flow_record(&g.flow, &g.common, g.cb, source->img, source_srgb,
                       (uint32_t)g.frame_index, (int)generations);
    }
    if (vkEndCommandBuffer(g.cb)) return 0;
    if (!submit_cb(g.cb)) return 0;
    source->layout = VK_IMAGE_LAYOUT_GENERAL;   // the copy read it, all images stay in GENERAL
    g.frame_index++;
    out->active = 1;
    out->generations = (int)generations;
    out->current = g.type == 2 ? fg_lsfg_current(g.lsfg, &g.common)
                               : fg_flow_current(&g.flow, &g.common);
    for (size_t i = 0; i < generations; i++) out->generated[i] = &g.common.out_im[i];
    if (!g.stat_since) g.stat_since = now_ns;
    g.stat_frames++;
    g.stat_generations += generations;
    if (g.stat_frames >= 600) {
        const double seconds = (double)(now_ns - g.stat_since) * 1.0e-9;
        VKLOG("[fg] %s: %.0f game FPS, %.1f generated frames per game frame (last %llu frames)",
              g.type == 2 ? "LSFG" : "optical flow", seconds > 0 ? (double)g.stat_frames / seconds : 0.0,
              (double)g.stat_generations / (double)g.stat_frames,
              (unsigned long long)g.stat_frames);
        g.stat_frames = g.stat_generations = 0;
        g.stat_since = now_ns;
    }
    return 1;
}

double fg_frame_interval(void) { return (double)fg_pacer_smoothed_interval(&g.pacer); }

void fg_shutdown(void) {
    if (g.have_cmd) { vkDeviceWaitIdle(V.dev); }
    destroy_chain();
    if (g.have_cmd) {
        if (g.fence) vkDestroyFence(V.dev, g.fence, NULL);
        if (g.pool) vkDestroyCommandPool(V.dev, g.pool, NULL);
        memset(&g.pacer, 0, sizeof g.pacer);
        g.have_cmd = 0;
        g.pool = VK_NULL_HANDLE;
        g.cb = VK_NULL_HANDLE;
        g.fence = VK_NULL_HANDLE;
        g.fence_pending = 0;
    }
}
