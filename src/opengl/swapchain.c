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
#include "formats.h"
#include "gpu.h"
#include "swapchain.h"
#include "utils.h"
#include "pl_thread.h"

struct priv {
    struct pl_sw_fns impl;

    struct pl_opengl_swapchain_params params;
    pl_opengl gl;
    bool has_sync;

    // current parameters
    pl_tex fbo;
    int fbo_id;

    // vsync fences
    int swapchain_depth;
    PL_ARRAY(GLsync) vsync_fences;
};

static const struct pl_sw_fns opengl_swapchain;

pl_swapchain pl_opengl_create_swapchain(pl_opengl pl_gl,
                              const struct pl_opengl_swapchain_params *params)
{
    pl_gpu gpu = pl_gl->gpu;

    if (params->max_swapchain_depth < 0) {
        PL_ERR(gpu, "Tried specifying negative swapchain depth?");
        return NULL;
    }

    if (!gl_make_current(pl_gl))
        return NULL;

    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    pl_swapchain_init(sw, &opengl_swapchain);
    sw->log = gpu->log;
    sw->gpu = gpu;
    sw->limits.max_latency   = params->max_swapchain_depth;
    sw->limits.max_active    = 1;
    sw->limits.implicit_size = true;

    struct priv *p = PL_PRIV(sw);
    p->params   = *params;
    p->has_sync = pl_opengl_has_ext(pl_gl, "GL_ARB_sync");
    p->gl       = pl_gl;

    gl_release_current(pl_gl);
    return sw;
}

static void gl_sw_destroy(pl_swapchain sw)
{
    pl_gpu gpu = sw->gpu;
    struct priv *p = PL_PRIV(sw);

    pl_gpu_flush(gpu);
    pl_tex_destroy(gpu, &p->fbo);
    pl_free((void *) sw);
}

static enum pl_swap_status
gl_sw_acquire(pl_swapchain sw, const struct pl_acquire_params *params)
{
    pl_gpu gpu = sw->gpu;
    struct priv *p = PL_PRIV(sw);
    struct gl_ctx *glctx = PL_PRIV(p->gl);
    const gl_funcs *gl = &glctx->func;

    if (!gl_make_current(p->gl))
        return PL_SWAP_ERR_INVALID;

    const int max_latency = sw->limits.max_latency;
    while (max_latency && p->vsync_fences.num >= max_latency) {
        switch (gl->ClientWaitSync(p->vsync_fences.elem[0], 0, params->timeout)) {
        case GL_ALREADY_SIGNALED:
        case GL_CONDITION_SATISFIED:
            gl->DeleteSync(p->vsync_fences.elem[0]);
            PL_ARRAY_REMOVE_AT(p->vsync_fences, 0);
            continue;
        case GL_TIMEOUT_EXPIRED:
            gl_release_current(p->gl);
            return PL_SWAP_ERR_TIMEOUT;
        default:
            gl_check_err(sw->gpu, "gl_sw_acquire: sync");
            gl_release_current(p->gl);
            return PL_SWAP_ERR_INVALID;
        }
    }

    bool ok = gl_check_err(sw->gpu, "gl_sw_acquire");
    gl_release_current(p->gl);
    if (!ok)
        return PL_SWAP_ERR_INVALID;

    int w = PL_DEF(params->width,  p->fbo ? p->fbo->params.w : 0);
    int h = PL_DEF(params->height, p->fbo ? p->fbo->params.h : 0);
    if (!w || !h)
        return PL_SWAP_ERR_UNKNOWN_SIZE;

    if (!p->fbo || p->fbo->params.w != w || p->fbo->params.h != h ||
        p->fbo_id != p->params.framebuffer.id)
    {
        pl_tex_destroy(gpu, &p->fbo);
        p->fbo = pl_opengl_wrap(gpu, pl_opengl_wrap_params(
            .framebuffer = p->params.framebuffer.id,
            .width       = w,
            .height      = h,
        ));
        if (!p->fbo) {
            PL_ERR(sw, "Failed wrapping OpenGL framebuffer!");
            return PL_SWAP_ERR_INVALID;
        }
    }

    if (!params->out_frame)
        return PL_SWAP_OK;

    const pl_fmt fmt = p->fbo->params.format;
    *params->out_frame = (struct pl_swapchain_frame) {
        .fbo         = p->fbo,
        .flipped     = !p->params.framebuffer.flipped,
        .color_space = pl_color_space_monitor,
        .color_repr = {
            .sys    = PL_COLOR_SYSTEM_RGB,
            .levels = PL_COLOR_LEVELS_FULL,
            .alpha  = fmt->num_components == 4 ? PL_ALPHA_PREMULTIPLIED
                                               : PL_ALPHA_UNKNOWN,
            .bits = {
                // Just use the red channel in the absence of anything more
                // sane to do, because the red channel is both guaranteed to
                // exist and also typically has the minimum number of bits
                // (which is arguably what matters for dithering)
                .sample_depth = fmt->component_depth[0],
                .color_depth  = fmt->component_depth[0],
            },
        },
    };

    return PL_SWAP_OK;
}

static enum pl_swap_status
gl_sw_present(pl_swapchain sw, const struct pl_present_params *params)
{
    struct priv *p = PL_PRIV(sw);
    struct gl_ctx *glctx = PL_PRIV(p->gl);
    const gl_funcs *gl = &glctx->func;

    if (!p->params.swap_buffers) {
        PL_ERR(sw, "`pl_swapchain_swap_buffers` called but no "
               "`params.swap_buffers` callback set!");
        return PL_SWAP_ERR_INVALID;
    }

    if (!gl_make_current(p->gl))
        return PL_SWAP_ERR_INVALID;

    p->params.swap_buffers(p->params.priv);
    if (p->has_sync && p->params.max_swapchain_depth) {
        GLsync fence = gl->FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (fence)
            PL_ARRAY_APPEND(sw, p->vsync_fences, fence);
    }

    bool ok = gl_check_err(sw->gpu, "gl_sw_present");
    gl_release_current(p->gl);
    return ok ? PL_SWAP_OK : PL_SWAP_ERR_INVALID;
}

void pl_opengl_swapchain_update_fb(pl_swapchain sw,
                                   const struct pl_opengl_framebuffer *fb)
{
    struct priv *p = PL_PRIV(sw);
    pl_mutex_lock(&p->impl.lock);
    p->params.framebuffer = *fb;
    pl_mutex_unlock(&p->impl.lock);
}

static const struct pl_sw_fns opengl_swapchain = {
    .destroy = gl_sw_destroy,
    .acquire = gl_sw_acquire,
    .present = gl_sw_present,
};
