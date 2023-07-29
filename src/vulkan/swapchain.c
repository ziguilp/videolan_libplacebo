/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "common.h"
#include "command.h"
#include "formats.h"
#include "utils.h"
#include "gpu.h"
#include "swapchain.h"
#include "pl_thread.h"

struct sem_pair {
    VkSemaphore in;
    VkSemaphore out;
};

struct priv {
    struct pl_sw_fns impl;

    struct vk_ctx *vk;
    VkSurfaceKHR surf;
    PL_ARRAY(VkSurfaceFormatKHR) formats;

    // current swapchain and metadata:
    struct pl_vulkan_swapchain_params params;
    VkSwapchainCreateInfoKHR protoInfo; // partially filled-in prototype
    VkSwapchainCreateInfoKHR activeInfo; // currently active state
    struct pl_hdr_metadata active_metadata; // currently active metadata
    VkSwapchainKHR swapchain;
    pl_rc_t frames_in_flight;       // number of frames currently queued
    int acquired_frames;

    // state of the images:
    PL_ARRAY(pl_tex) images;        // pl_tex wrappers for the VkImages
    PL_ARRAY(struct sem_pair) sems; // pool of semaphores used to synchronize images
    int idx_sems;                   // index of next free semaphore pair
};

static const struct pl_sw_fns vulkan_swapchain;

static bool map_color_space(VkColorSpaceKHR space, struct pl_color_space *out)
{
    switch (space) {
    // Note: This is technically against the spec, but more often than not
    // it's the correct result since `SRGB_NONLINEAR` is just a catch-all
    // for any sort of typical SDR curve, which is better approximated by
    // `pl_color_space_monitor`.
    case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:
        *out = pl_color_space_monitor;
        return true;

    case VK_COLOR_SPACE_BT709_NONLINEAR_EXT:
        *out = pl_color_space_monitor;
        return true;
    case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_DISPLAY_P3,
            .transfer  = PL_COLOR_TRC_BT_1886,
        };
        return true;
    case VK_COLOR_SPACE_DCI_P3_LINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_DCI_P3,
            .transfer  = PL_COLOR_TRC_LINEAR,
        };
        return true;
    case VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_DCI_P3,
            .transfer  = PL_COLOR_TRC_BT_1886,
        };
        return true;
    case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
    case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
        // TODO
        return false;
    case VK_COLOR_SPACE_BT709_LINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_DCI_P3,
            .transfer  = PL_COLOR_TRC_LINEAR,
        };
        return true;
    case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_BT_2020,
            .transfer  = PL_COLOR_TRC_LINEAR,
        };
        return true;
    case VK_COLOR_SPACE_HDR10_ST2084_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_BT_2020,
            .transfer  = PL_COLOR_TRC_PQ,
        };
        return true;
    case VK_COLOR_SPACE_DOLBYVISION_EXT:
        // Unlikely to ever be implemented
        return false;
    case VK_COLOR_SPACE_HDR10_HLG_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_BT_2020,
            .transfer  = PL_COLOR_TRC_HLG,
        };
        return true;
    case VK_COLOR_SPACE_ADOBERGB_LINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_ADOBE,
            .transfer  = PL_COLOR_TRC_LINEAR,
        };
        return true;
    case VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT:
        *out = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_ADOBE,
            .transfer  = PL_COLOR_TRC_GAMMA22,
        };
        return true;
    case VK_COLOR_SPACE_PASS_THROUGH_EXT:
        *out = pl_color_space_unknown;
        return true;

#ifdef VK_AMD_display_native_hdr
    case VK_COLOR_SPACE_DISPLAY_NATIVE_AMD:
        // TODO
        return false;
#endif

    default: return false;
    }
}

pl_swapchain pl_vulkan_create_swapchain(pl_vulkan plvk,
                              const struct pl_vulkan_swapchain_params *params)
{
    struct vk_ctx *vk = PL_PRIV(plvk);
    pl_gpu gpu = plvk->gpu;

    if (!vk->CreateSwapchainKHR) {
        PL_ERR(gpu, VK_KHR_SWAPCHAIN_EXTENSION_NAME " not enabled!");
        return NULL;
    }

    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    pl_swapchain_init(sw, &vulkan_swapchain);
    sw->log = vk->log;
    sw->gpu = gpu;

    int latency = PL_DEF(params->swapchain_depth, 3);
    sw->limits.max_latency   = latency;
    sw->limits.max_active    = latency;
    sw->limits.async_present = true;
    pl_assert(latency > 0);

    struct priv *p = PL_PRIV(sw);
    atomic_init(&p->frames_in_flight, 0);
    p->params    = *params;
    p->vk        = vk;
    p->surf      = params->surface;
    p->protoInfo = (VkSwapchainCreateInfoKHR) {
        .sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface          = p->surf,
        .imageArrayLayers = 1, // non-stereoscopic
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .minImageCount    = latency + 1, // +1 for the active/visible FBO
        .presentMode      = params->present_mode,
        .clipped          = true,
    };

    // Make sure the swapchain present mode is supported
    VkPresentModeKHR *modes = NULL;
    uint32_t num_modes = 0;
    VK(vk->GetPhysicalDeviceSurfacePresentModesKHR(vk->physd, p->surf, &num_modes, NULL));
    modes = pl_calloc_ptr(NULL, num_modes, modes);
    VK(vk->GetPhysicalDeviceSurfacePresentModesKHR(vk->physd, p->surf, &num_modes, modes));

    bool supported = false;
    for (int i = 0; i < num_modes; i++)
        supported |= (modes[i] == p->protoInfo.presentMode);
    pl_free_ptr(&modes);

    if (!supported) {
        PL_WARN(vk, "Requested swap mode unsupported by this device, falling "
                "back to VK_PRESENT_MODE_FIFO_KHR");
        p->protoInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    }

    // Enumerate the supported surface color spaces
    uint32_t num_formats = 0;
    VK(vk->GetPhysicalDeviceSurfaceFormatsKHR(vk->physd, p->surf, &num_formats, NULL));
    PL_ARRAY_RESIZE(sw, p->formats, num_formats);
    VK(vk->GetPhysicalDeviceSurfaceFormatsKHR(vk->physd, p->surf, &num_formats, p->formats.elem));
    p->formats.num = num_formats;

    PL_INFO(gpu, "Available surface configurations:");
    for (int i = 0; i < p->formats.num; i++) {
        PL_INFO(gpu, "    %d: %-40s %s", i,
                vk_fmt_name(p->formats.elem[i].format),
                vk_csp_name(p->formats.elem[i].colorSpace));
    }

    return sw;

error:
    pl_free(modes);
    pl_free(sw);
    return NULL;
}

static void vk_sw_destroy(pl_swapchain sw)
{
    pl_gpu gpu = sw->gpu;
    struct priv *p = PL_PRIV(sw);
    struct vk_ctx *vk = p->vk;

    pl_gpu_flush(gpu);
    vk_wait_idle(vk);

    // Vulkan offers no way to know when a queue presentation command is done,
    // leading to spec-mandated undefined behavior when destroying resources
    // tied to the swapchain. Use an extra `vkQueueWaitIdle` on all of the
    // queues we may have oustanding presentation calls on, to hopefully inform
    // the driver that we want to wait until the device is truly idle.
    for (int i = 0; i < vk->pool_graphics->num_queues; i++)
        vk->QueueWaitIdle(vk->pool_graphics->queues[i]);

    for (int i = 0; i < p->images.num; i++)
        pl_tex_destroy(gpu, &p->images.elem[i]);
    for (int i = 0; i < p->sems.num; i++) {
        vk->DestroySemaphore(vk->dev, p->sems.elem[i].in, PL_VK_ALLOC);
        vk->DestroySemaphore(vk->dev, p->sems.elem[i].out, PL_VK_ALLOC);
    }

    vk->DestroySwapchainKHR(vk->dev, p->swapchain, PL_VK_ALLOC);
    pl_free((void *) sw);
}

static void destroy_swapchain(struct vk_ctx *vk, void *swapchain)
{
    vk->DestroySwapchainKHR(vk->dev, vk_unwrap_handle(swapchain), PL_VK_ALLOC);
}

static enum pl_swap_status
update_swapchain(pl_swapchain sw, const struct pl_acquire_params *params)
{
    pl_gpu gpu = sw->gpu;
    struct priv *p = PL_PRIV(sw);
    struct vk_ctx *vk = p->vk;

    VkSwapchainCreateInfoKHR info = p->protoInfo;
    VkImage *vkimages = NULL;
    uint32_t num_images = 0;

    // Query the supported capabilities and update this struct as needed
    VkSurfaceCapabilitiesKHR caps = {0};
    VK(vk->GetPhysicalDeviceSurfaceCapabilitiesKHR(vk->physd, p->surf, &caps));

    // Check for hidden/invisible window
    if (!caps.currentExtent.width || !caps.currentExtent.height) {
        PL_DEBUG(sw, "maxImageExtent reported as 0x0, hidden window? skipping");
        return PL_SWAP_ERR_NOT_READY;
    }

    // Pick surface format best matching this hint
    bool hint_csp_set = params->hint.primaries || params->hint.transfer;
    if (!hint_csp_set && p->activeInfo.imageFormat) {
        // Re-use previous surface format if nothing hinted
        info.imageFormat = p->activeInfo.imageFormat;
        info.imageColorSpace = p->activeInfo.imageColorSpace;
        goto skip_hint;
    }

    bool wide_gamut = pl_color_primaries_is_wide_gamut(params->hint.primaries);
    bool prefer_hdr = pl_color_transfer_is_hdr(params->hint.transfer);
    int best_score = 0;

    for (int i = 0; i < p->formats.num; i++) {
        // Color space / format whitelist
        struct pl_color_space space;
        if (!map_color_space(p->formats.elem[i].colorSpace, &space))
            continue;

        bool disable10 = !pl_color_transfer_is_hdr(space.transfer) &&
                         p->params.disable_10bit_sdr;

        switch (p->formats.elem[i].format) {
        // Only accept floating point formats for linear curves
        case VK_FORMAT_R16G16B16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32B32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R64G64B64_SFLOAT:
        case VK_FORMAT_R64G64B64A64_SFLOAT:
            if (space.transfer == PL_COLOR_TRC_LINEAR)
                break; // accept
            continue;

        // Only accept 8 bit for non-HDR curves
        case VK_FORMAT_R8G8B8_UNORM:
        case VK_FORMAT_B8G8R8_UNORM:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
            if (!pl_color_transfer_is_hdr(space.transfer))
                break; // accept
            continue;

        // Only accept 10 bit formats for non-linear curves
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            if (space.transfer != PL_COLOR_TRC_LINEAR && !disable10)
                break; // accept
            continue;

        // Accept 16-bit formats for everything
        case VK_FORMAT_R16G16B16_UNORM:
        case VK_FORMAT_R16G16B16A16_UNORM:
            if (!disable10)
                break; // accept
            continue;

        default: continue;
        }

        // Make sure we can wrap this format to a meaningful, valid pl_fmt
        for (int n = 0; n < gpu->num_formats; n++) {
            pl_fmt plfmt = gpu->formats[n];
            const struct vk_format **pvkfmt = PL_PRIV(plfmt);
            if ((*pvkfmt)->tfmt != p->formats.elem[i].format)
                continue;

            enum pl_fmt_caps render_caps = 0;
            render_caps |= PL_FMT_CAP_RENDERABLE;
            render_caps |= PL_FMT_CAP_BLITTABLE;
            if ((plfmt->caps & render_caps) != render_caps)
                continue;

            // format valid, use it if it has a higher score
            int score = 0;
            for (int c = 0; c < 3; c++)
                score += plfmt->component_depth[c];
            if (pl_color_primaries_is_wide_gamut(space.primaries) == wide_gamut)
                score += 1000;
            if (space.primaries == params->hint.primaries)
                score += 2000;
            if (pl_color_transfer_is_hdr(space.transfer) == prefer_hdr)
                score += 10000;
            if (space.transfer == params->hint.transfer)
                score += 20000;

            switch (plfmt->type) {
            case PL_FMT_UNKNOWN: break;
            case PL_FMT_UINT: break;
            case PL_FMT_SINT: break;
            case PL_FMT_UNORM: score += 500; break;
            case PL_FMT_SNORM: score += 400; break;
            case PL_FMT_FLOAT: score += 300; break;
            case PL_FMT_TYPE_COUNT: pl_unreachable();
            };

            if (score > best_score) {
                best_score = score;
                info.imageFormat = p->formats.elem[i].format;
                info.imageColorSpace = p->formats.elem[i].colorSpace;
                break;
            }
        }
    }

    if (!best_score) {
        PL_ERR(vk, "Failed picking any valid, renderable surface format!");
        return PL_SWAP_ERR_INVALID;
    }

skip_hint:;

    // Pick alpha mode, sorted by preference
    static const VkCompositeAlphaFlagsKHR alphaModes[] = {
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
    };

    for (int i = 0; i < PL_ARRAY_SIZE(alphaModes); i++) {
        if (caps.supportedCompositeAlpha & alphaModes[i]) {
            info.compositeAlpha = alphaModes[i];
            break;
        }
    }

    if (!info.compositeAlpha) {
        PL_ERR(sw, "Failed picking alpha compositing mode (caps: 0x%x)",
               caps.supportedCompositeAlpha);
        return PL_SWAP_ERR_INVALID;
    }

    // Note: We could probably also allow picking a surface transform that
    // flips the framebuffer and set `pl_swapchain_frame.flipped`, but this
    // doesn't appear to be necessary for any vulkan implementations.
    static const VkSurfaceTransformFlagsKHR rotModes[] = {
        VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR,
    };

    for (int i = 0; i < PL_ARRAY_SIZE(rotModes); i++) {
        if (caps.supportedTransforms & rotModes[i]) {
            info.preTransform = rotModes[i];
            break;
        }
    }

    if (!info.preTransform) {
        PL_ERR(sw, "Failed picking surface transform mode (caps: 0x%x)",
               caps.supportedTransforms);
        return PL_SWAP_ERR_INVALID;
    }

    info.minImageCount = PL_MAX(info.minImageCount, caps.minImageCount);
    if (caps.maxImageCount)
        info.minImageCount = PL_MIN(info.minImageCount, caps.maxImageCount);

    // Default the requested size based on the reported extent
    int w = params->width, h = params->height;
    if (caps.currentExtent.width != 0xFFFFFFFF)
        w = PL_DEF(w, caps.currentExtent.width);
    if (caps.currentExtent.height != 0xFFFFFFFF)
        h = PL_DEF(h, caps.currentExtent.height);

    // Re-use the existing size if needed/possible
    w = PL_DEF(w, p->activeInfo.imageExtent.width);
    h = PL_DEF(h, p->activeInfo.imageExtent.height);
    if (!w || !h)
        return PL_SWAP_ERR_UNKNOWN_SIZE;

    // Clamp the extent based on the supported limits
    w = PL_CLAMP(w, caps.minImageExtent.width,  caps.maxImageExtent.width);
    h = PL_CLAMP(h, caps.minImageExtent.height, caps.maxImageExtent.height);
    info.imageExtent = (VkExtent2D) { w, h };

    // We just request whatever makes sense, and let the pl_vk decide what
    // pl_tex_params that translates to. That said, we still need to intersect
    // the swapchain usage flags with the format usage flags
    VkImageUsageFlags req_flags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageUsageFlags opt_flags = VK_IMAGE_USAGE_STORAGE_BIT;

    info.imageUsage = caps.supportedUsageFlags & (req_flags | opt_flags);
    VkFormatProperties fmtprop = {0};
    vk->GetPhysicalDeviceFormatProperties(vk->physd, info.imageFormat, &fmtprop);

#define CHECK(usage, feature) \
    if (!((fmtprop.optimalTilingFeatures & VK_FORMAT_FEATURE_##feature##_BIT))) \
        info.imageUsage &= ~VK_IMAGE_USAGE_##usage##_BIT

    CHECK(COLOR_ATTACHMENT, COLOR_ATTACHMENT);
    CHECK(TRANSFER_DST, TRANSFER_DST);
    CHECK(STORAGE, STORAGE_IMAGE);

    if ((info.imageUsage & req_flags) != req_flags) {
        PL_ERR(sw, "The swapchain doesn't support rendering and blitting!");
        return PL_SWAP_ERR_INVALID;
    }

    if (memcmp(&info, &p->activeInfo, sizeof(info)) == 0)
        return PL_SWAP_OK; // no change

    // Try and re-use this swapchain in suboptimal configuration
    if (p->acquired_frames)
        return PL_SWAP_SUBOPTIMAL;


#ifdef VK_EXT_full_screen_exclusive
    // Explicitly disallow full screen exclusive mode if possible,
    // do this after the memcmp above to avoid depending on local address
    static const VkSurfaceFullScreenExclusiveInfoEXT fsinfo = {
        .sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT,
        .fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT,
    };
    if (vk->AcquireFullScreenExclusiveModeEXT)
        vk_link_struct(&info, &fsinfo);
#endif

    PL_DEBUG(sw, "(Re)creating swapchain:");
    PL_DEBUG(sw, "    image size: %dx%d (min %dx%d < cur %dx%d < max %dx%d)",
             info.imageExtent.width, info.imageExtent.height,
             caps.minImageExtent.width, caps.minImageExtent.height,
             caps.currentExtent.width, caps.currentExtent.height,
             caps.maxImageExtent.width, caps.maxImageExtent.height);
    PL_DEBUG(vk, "    surface format: %s + %s", vk_fmt_name(info.imageFormat),
                                              vk_csp_name(info.imageColorSpace));
    PL_TRACE(sw, "    image count: %d (min %d max %d)",
             (int) info.minImageCount, (int) caps.minImageCount,
             (int) caps.maxImageCount);
    PL_TRACE(sw, "    alpha compositing mode: %s", vk_alpha_mode(info.compositeAlpha));
    PL_TRACE(sw, "    surface transform: %s", vk_surface_transform(info.preTransform));

#ifdef PL_HAVE_UNIX
    // Work-around nvidia-specific swapchain resizing bug, where asynchronous
    // swapchain recreation results in crashing the implementation
    if (vk->props.vendorID == VK_VENDOR_ID_NVIDIA) {
        vk->DeviceWaitIdle(vk->dev);
        vk_wait_idle(vk);
    }
#endif

    // Calling `vkCreateSwapchainKHR` puts sinfo.oldSwapchain into a retired
    // state whether the call succeeds or not, so we always need to garbage
    // collect it afterwards - asynchronously as it may still be in use
    info.oldSwapchain = p->swapchain;
    p->swapchain = VK_NULL_HANDLE;
    VkResult res = vk->CreateSwapchainKHR(vk->dev, &info, PL_VK_ALLOC, &p->swapchain);
    vk_dev_callback(vk, (vk_cb) destroy_swapchain, vk, vk_wrap_handle(info.oldSwapchain));
    PL_VK_ASSERT(res, "vk->CreateSwapchainKHR(...)");
    p->activeInfo = info;
    p->activeInfo.pNext = NULL;
    p->activeInfo.oldSwapchain = VK_NULL_HANDLE;
    p->active_metadata = pl_hdr_metadata_empty;

    // Get the new swapchain images
    VK(vk->GetSwapchainImagesKHR(vk->dev, p->swapchain, &num_images, NULL));
    vkimages = pl_calloc_ptr(NULL, num_images, vkimages);
    VK(vk->GetSwapchainImagesKHR(vk->dev, p->swapchain, &num_images, vkimages));
    for (int i = 0; i < num_images; i++)
        PL_VK_NAME(IMAGE, vkimages[i], "swapchain");

    // If needed, allocate some more semaphores
    while (num_images > p->sems.num) {
        VkSemaphore sem_in = VK_NULL_HANDLE, sem_out = VK_NULL_HANDLE;
        static const VkSemaphoreCreateInfo seminfo = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        };
        VK(vk->CreateSemaphore(vk->dev, &seminfo, PL_VK_ALLOC, &sem_in));
        VK(vk->CreateSemaphore(vk->dev, &seminfo, PL_VK_ALLOC, &sem_out));
        PL_VK_NAME(SEMAPHORE, sem_in, "swapchain in");
        PL_VK_NAME(SEMAPHORE, sem_out, "swapchain out");

        PL_ARRAY_APPEND(sw, p->sems, (struct sem_pair) {
            .in = sem_in,
            .out = sem_out,
        });
    }

    // Recreate the pl_tex wrappers
    for (int i = 0; i < p->images.num; i++)
        pl_tex_destroy(gpu, &p->images.elem[i]);
    p->images.num = 0;

    for (int i = 0; i < num_images; i++) {
        const VkExtent2D *ext = &info.imageExtent;
        pl_tex tex = pl_vulkan_wrap(gpu, pl_vulkan_wrap_params(
            .image  = vkimages[i],
            .width  = ext->width,
            .height = ext->height,
            .format = info.imageFormat,
            .usage  = info.imageUsage,
        ));
        if (!tex)
            goto error;
        PL_ARRAY_APPEND(sw, p->images, tex);
    }

    /* TODO: bits
    */

    pl_free(vkimages);
    return PL_SWAP_OK;

error:
    PL_ERR(vk, "Failed (re)creating swapchain!");
    pl_free(vkimages);
    vk->DestroySwapchainKHR(vk->dev, p->swapchain, PL_VK_ALLOC);
    p->activeInfo = (VkSwapchainCreateInfoKHR) {0};
    p->active_metadata = pl_hdr_metadata_empty;
    p->swapchain = VK_NULL_HANDLE;
    return PL_SWAP_ERR_INVALID;
}

// Updates `params->out_frame` and also sets HDR metadata
static void acquire_frame(pl_swapchain sw, pl_tex fbo,
                          const struct pl_acquire_params *params)
{
    struct priv *p = PL_PRIV(sw);
    struct vk_ctx *vk = p->vk;
    p->acquired_frames++;

    // The channel with the most bits is probably the most authoritative about
    // the actual color information (consider e.g. a2bgr10). Slight downside
    // in that it results in rounding r/b for e.g. rgb565, but we don't pick
    // surfaces with fewer than 8 bits anyway, so let's not care for now.
    pl_fmt fmt = fbo->params.format;
    int bits = 0;
    for (int i = 0; i < fmt->num_components; i++)
        bits = PL_MAX(bits, fmt->component_depth[i]);

    enum pl_alpha_mode alpha_mode;
    switch (p->activeInfo.compositeAlpha) {
    case VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR:
        alpha_mode = PL_ALPHA_INDEPENDENT;
        break;
    case VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR:
        alpha_mode = PL_ALPHA_PREMULTIPLIED;
        break;
    default:
        alpha_mode = PL_ALPHA_UNKNOWN;
        break;
    }

    *params->out_frame = (struct pl_swapchain_frame) {
        .fbo     = fbo,
        .flipped = false,
        .color_repr = {
            .sys    = PL_COLOR_SYSTEM_RGB,
            .levels = PL_COLOR_LEVELS_FULL,
            .alpha  = alpha_mode,
            .bits = {
                .sample_depth = bits,
                .color_depth = bits,
            },
        },
    };

    struct pl_color_space *csp = &params->out_frame->color_space;
    map_color_space(p->activeInfo.imageColorSpace, csp);

    // Update HDR metadata if supported/required
    if (!vk->SetHdrMetadataEXT)
        return;

    // Ignore HDR metadata requests for SDR swapchains
    if (!pl_color_transfer_is_hdr(csp->transfer))
        return;

    // Whitelist only values that we support signalling metadata for
    struct pl_hdr_metadata fix = {
        .prim     = params->hint.hdr.prim,
        .min_luma = params->hint.hdr.min_luma,
        .max_luma = params->hint.hdr.max_luma,
        .max_cll  = params->hint.hdr.max_cll,
        .max_fall = params->hint.hdr.max_fall,
    };

    // Ignore no-op changes
    if (pl_hdr_metadata_equal(&fix, &p->active_metadata))
        return;

    vk->SetHdrMetadataEXT(vk->dev, 1, &p->swapchain, &(VkHdrMetadataEXT) {
        .sType                     = VK_STRUCTURE_TYPE_HDR_METADATA_EXT,
        .displayPrimaryRed         = { fix.prim.red.x,   fix.prim.red.y },
        .displayPrimaryGreen       = { fix.prim.green.x, fix.prim.green.y },
        .displayPrimaryBlue        = { fix.prim.blue.x,  fix.prim.blue.y },
        .whitePoint                = { fix.prim.white.x, fix.prim.white.y },
        .maxLuminance              = fix.max_luma,
        .minLuminance              = fix.min_luma,
        .maxContentLightLevel      = fix.max_cll,
        .maxFrameAverageLightLevel = fix.max_fall,
    });

    // Forward and remember applied HDR colorimetry metadata
    csp->hdr = p->active_metadata = fix;
}

static enum pl_swap_status
vk_sw_acquire(pl_swapchain sw, const struct pl_acquire_params *params)
{
    struct priv *p = PL_PRIV(sw);
    struct vk_ctx *vk = p->vk;
    enum pl_swap_status ret;

    while (pl_rc_count(&p->frames_in_flight) >= sw->limits.max_latency) {
        if (!vk_poll_commands(p->vk, params->timeout))
            return PL_SWAP_ERR_TIMEOUT;
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        if ((ret = update_swapchain(sw, params)) < 0)
            return ret;

        if (!params->out_frame)
            return PL_SWAP_OK;

        uint32_t imgidx = 0;
        VkSemaphore sem_in = p->sems.elem[p->idx_sems].in;
        VkResult res = vk->AcquireNextImageKHR(vk->dev, p->swapchain, params->timeout,
                                               sem_in, VK_NULL_HANDLE, &imgidx);

        switch (res) {
        case VK_SUBOPTIMAL_KHR:
        case VK_SUCCESS:
            PL_TRACE(vk, "vkAcquireNextImageKHR signals 0x%"PRIx64, (uint64_t) sem_in);
            const pl_tex fbo = p->images.elem[imgidx];
            pl_vulkan_release_ex(sw->gpu, pl_vulkan_release_params(
                .tex        = fbo,
                .layout     = VK_IMAGE_LAYOUT_UNDEFINED,
                .qf         = VK_QUEUE_FAMILY_IGNORED,
                .semaphore  = { sem_in },
            ));
            acquire_frame(sw, fbo, params);
            if (res == VK_SUBOPTIMAL_KHR || ret == PL_SWAP_SUBOPTIMAL)
                return PL_SWAP_SUBOPTIMAL;
            return PL_SWAP_OK;

        case VK_TIMEOUT:
        case VK_NOT_READY:
            return PL_SWAP_ERR_TIMEOUT;

        case VK_ERROR_OUT_OF_DATE_KHR:
            continue; // retry

        default:
            PL_ERR(vk, "Failed acquiring swapchain image: %s", vk_res_str(res));
            return PL_SWAP_ERR_INVALID;
        }
    }

    // If we've exhausted the number of attempts to acquire the image,
    // just give up silently and let the user retry some time later.
    return PL_SWAP_ERR_NOT_READY;
}

static void present_cb(struct priv *p, void *arg)
{
    (void) pl_rc_deref(&p->frames_in_flight);
}

static enum pl_swap_status
vk_sw_present(pl_swapchain sw, const struct pl_present_params *params)
{
    pl_gpu gpu = sw->gpu;
    struct priv *p = PL_PRIV(sw);
    struct vk_ctx *vk = p->vk;
    const pl_tex fbo = *params->fbo;

    uint32_t idx;
    for (idx = 0; idx < p->images.num; idx++) {
        if (p->images.elem[idx] == fbo)
            goto found;
    }

    pl_unreachable();

found:
    pl_assert(p->swapchain);
    pl_assert(p->acquired_frames > 0);
    p->acquired_frames--;

    VkSemaphore sem_out = p->sems.elem[p->idx_sems++].out;
    p->idx_sems %= p->sems.num;

    bool held = pl_vulkan_hold_ex(gpu, pl_vulkan_hold_params(
        .tex        = fbo,
        .layout     = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .qf         = VK_QUEUE_FAMILY_IGNORED,
        .semaphore  = { sem_out },
    ));

    if (!held) {
        PL_ERR(gpu, "Failed holding swapchain image for presentation!");
        return PL_SWAP_ERR_INVALID;
    }

    struct vk_cmd *cmd = pl_vk_steal_cmd(gpu);
    if (!cmd)
        return PL_SWAP_ERR_INVALID;

    pl_rc_ref(&p->frames_in_flight);
    vk_cmd_callback(cmd, (vk_cb) present_cb, p, NULL);
    if (!vk_cmd_submit(&cmd))
        return PL_SWAP_ERR_INVALID;

    struct vk_cmdpool *pool = vk->pool_graphics;
    int qidx = pool->idx_queues;
    VkQueue queue = pool->queues[qidx];

    vk_rotate_queues(p->vk);
    vk_malloc_garbage_collect(vk->ma);

    VkPresentInfoKHR pinfo = {
        .sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores    = &sem_out,
        .swapchainCount     = 1,
        .pSwapchains        = &p->swapchain,
        .pImageIndices      = &idx,
    };

    PL_TRACE(vk, "vkQueuePresentKHR waits on 0x%"PRIx64, (uint64_t) sem_out);
    vk->lock_queue(vk->queue_ctx, pool->qf, qidx);
    VkResult res = vk->QueuePresentKHR(queue, &pinfo);
    vk->unlock_queue(vk->queue_ctx, pool->qf, qidx);

    switch (res) {
    case VK_SUCCESS:
        return PL_SWAP_OK;
    case VK_SUBOPTIMAL_KHR:
        return PL_SWAP_SUBOPTIMAL;
    case VK_ERROR_OUT_OF_DATE_KHR:
        return PL_SWAP_ERR_INCOMPATIBLE;
    default:
        PL_ERR(vk, "Failed presenting to queue %p: %s", (void *) queue,
               vk_res_str(res));
        return PL_SWAP_ERR_INVALID;
    }
}

bool pl_vulkan_swapchain_suboptimal(pl_swapchain sw)
{
    return false; // TODO: can this be re-implemented?
}

static const struct pl_sw_fns vulkan_swapchain = {
    .destroy = vk_sw_destroy,
    .acquire = vk_sw_acquire,
    .present = vk_sw_present,
};
