// Android port, frame generation: common pieces shared by the optical-flow and
// LSFG chains (images, compute pipelines, the source copy and a global setup
// command buffer for image layout transitions).
#pragma once

#include "gfx_framegen.h"

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    VkFormat fmt;
    VkExtent2D extent;
} fg_img;

typedef struct {
    VkExtent2D extent;
    VkFormat internal_fmt;   // UNORM, values the chains work in
    VkFormat present_fmt;    // the source's encoding, for the swapchain choice
    fg_img out[FG_MAX_GENERATIONS];
    vkimg_t out_im[FG_MAX_GENERATIONS];
} fg_common;

// Image helpers: create records the UNDEFINED -> GENERAL transition in the
// setup command buffer that fg_configure_frame opens around a chain's configure.
int fg_make_image(fg_img *image, VkFormat fmt, VkExtent2D extent, VkImageUsageFlags usage);
void fg_drop_image(fg_img *image);
void fg_wrap_present(vkimg_t *w, fg_img *image, fg_common *common);
void fg_copy_source(VkCommandBuffer cb, VkImage source, VkImage destination, int source_srgb,
                    VkExtent2D extent);
void fg_compute_barrier(VkCommandBuffer cb);
void fg_image_barrier(VkCommandBuffer cb, VkImage image, VkImageLayout old_layout,
                      VkImageLayout new_layout);

// A compute pipeline with one binding a descriptor type in `types`, in order
// from binding 0 (as Lichii's LsfgDescriptorWriter writes them).
int fg_compute_pipeline(const uint32_t *spv, uint32_t nwords, const VkDescriptorType *types,
                        uint32_t ntypes, uint32_t push_size, VkDescriptorSetLayout *set_layout,
                        VkPipelineLayout *pipe_layout, VkPipeline *pipeline);
VkDescriptorSet fg_alloc_set(VkDescriptorPool pool, VkDescriptorSetLayout layout);

// ---- optical flow (Lichii's OpticalFlowFrameGen) ----
#define FG_FLOW_LEVELS 5
typedef struct {
    VkExtent2D extent;
    fg_img luma[2];      // RGBA16F per frame parity
    fg_img motion;       // RGBA16F
} fg_flow_level;

typedef struct {
    fg_common *common;
    VkSampler linear;
    VkDescriptorSetLayout down_dsl, search_dsl, interp_dsl;
    VkPipelineLayout down_pl, search_pl, interp_pl;
    VkPipeline down_pipe, search_pipe, interp_pipe;
    VkDescriptorPool pool;
    VkDescriptorSet down[2][FG_FLOW_LEVELS];
    VkDescriptorSet search[2][FG_FLOW_LEVELS];
    VkDescriptorSet interp[FG_MAX_GENERATIONS];
    fg_img current, history;      // internal UNORM, current frame and the one before it
    fg_flow_level levels[FG_FLOW_LEVELS];
    uint32_t parity;
    uint32_t frame_count;
    int has_history;
    int flow_valid;
    vkimg_t current_im;
} fg_flow;

int fg_flow_configure(fg_flow *f, fg_common *common);
void fg_flow_destroy(fg_flow *f);
void fg_flow_record(fg_flow *f, fg_common *common, VkCommandBuffer cb, VkImage source,
                    int source_srgb, uint32_t frame_index, int generations);
vkimg_t *fg_flow_current(fg_flow *f, fg_common *common);

// ---- LSFG (Lichii's LsfgChain) ----
typedef struct fg_lsfg fg_lsfg;
int fg_lsfg_create(fg_lsfg **out, fg_common *common, float flow_scale, const char *dll_path,
                   int fp16_supported);
void fg_lsfg_destroy(fg_lsfg *l);
void fg_lsfg_record(fg_lsfg *l, fg_common *common, VkCommandBuffer cb, VkImage source,
                    int source_srgb, uint32_t frame_index, int generations, int shared);
vkimg_t *fg_lsfg_current(fg_lsfg *l, fg_common *common);
