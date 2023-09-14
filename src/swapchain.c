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
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

#include "common.h"
#include "log.h"
#include "swapchain.h"

void pl_swapchain_init(pl_swapchain sw, const struct pl_sw_fns *impl)
{
    struct pl_sw_fns *p = PL_PRIV(sw);
    memcpy(p, impl, sizeof(*impl));
    pl_mutex_init(&p->lock);
}

void pl_swapchain_destroy(pl_swapchain *ptr)
{
    pl_swapchain sw = *ptr;
    if (!sw)
        return;

    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_destroy(&impl->lock);
    impl->destroy(sw);
    *ptr = NULL;
}

enum pl_swap_status
pl_swapchain_acquire(pl_swapchain sw, const struct pl_acquire_params *params)
{
    struct pl_acquire_params fix = *params;
    pl_color_space_infer(&fix.hint); // ensure validity
    params = &fix;

    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_lock(&impl->lock);
    if (impl->active_fbos.num >= sw->limits.max_active) {
        pl_mutex_unlock(&impl->lock);
        return PL_SWAP_ERR_MAX_FRAMES;
    }

    enum pl_swap_status ret = impl->acquire(sw, params);
    if (ret >= 0 && params->out_frame) {
        pl_tex fbo = params->out_frame->fbo;
        PL_ARRAY_APPEND(sw, impl->active_fbos, fbo);
        impl->last_w = fbo->params.w;
        impl->last_h = fbo->params.h;
    }
    pl_mutex_unlock(&impl->lock);
    return ret;
}

static int fbo_idx(const struct pl_sw_fns *impl, pl_tex fbo)
{
    for (int i = 0; i < impl->active_fbos.num; i++) {
        if (impl->active_fbos.elem[i] == fbo)
            return i;
    }

    return -1;
}

enum pl_swap_status
pl_swapchain_present(pl_swapchain sw, const struct pl_present_params *params)
{
    pl_tex fbo = *params->fbo;
    if (!fbo)
        return PL_SWAP_OK;

    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_lock(&impl->lock);
    int idx = fbo_idx(impl, fbo);
    if (idx < 0) {
        pl_mutex_unlock(&impl->lock);
        PL_ERR(sw, "Trying to present non-acquired FBO %p? API usage bug!", fbo);
        return PL_SWAP_ERR_INVALID;
    }

    PL_ARRAY_REMOVE_AT(impl->active_fbos, idx);
    enum pl_swap_status ret = impl->present(sw, params);
    pl_mutex_unlock(&impl->lock);
    *params->fbo = NULL;
    return ret;
}

// Backwards compatibility shims
int pl_swapchain_latency(pl_swapchain sw)
{
    return sw->limits.max_latency;
}

bool pl_swapchain_resize(pl_swapchain sw, int *pw, int *ph)
{
    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_lock(&impl->lock);
    int w = pw ? *pw : 0, h = ph ? *ph : 0;
    w = PL_DEF(w, impl->last_w);
    h = PL_DEF(h, impl->last_h);
    enum pl_swap_status ret = impl->acquire(sw, pl_acquire_params(
        .width  = w,
        .height = h,
        .hint   = impl->hint,
    ));
    if (ret != PL_SWAP_OK) {
        pl_mutex_unlock(&impl->lock);
        return false;
    }

    impl->last_w = w;
    impl->last_h = h;
    pl_mutex_unlock(&impl->lock);

    if (pw)
        *pw = w;
    if (ph)
        *ph = h;
    return true;
}

void pl_swapchain_colorspace_hint(pl_swapchain sw, const struct pl_color_space *hint)
{
    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_lock(&impl->lock);
    impl->hint = hint ? *hint : (struct pl_color_space) {0};
    pl_mutex_unlock(&impl->lock);
}

bool pl_swapchain_start_frame(pl_swapchain sw, struct pl_swapchain_frame *out_frame)
{
    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_lock(&impl->lock);
    if (impl->active_fbos.num) {
        pl_mutex_unlock(&impl->lock);
        PL_ERR(sw, "Trying to pl_swapchain_start_frame with frames already acquired!");
        return false;
    }

    enum pl_swap_status ret = impl->acquire(sw, pl_acquire_params(
        .out_frame = out_frame,
        .timeout = UINT64_MAX,
        .width = impl->last_w,
        .height = impl->last_h,
        .hint = impl->hint,
    ));

    if (ret >= 0) {
        pl_tex fbo = out_frame->fbo;
        PL_ARRAY_APPEND(sw, impl->active_fbos, fbo);
        impl->last_w = fbo->params.w;
        impl->last_h = fbo->params.h;
    }
    pl_mutex_unlock(&impl->lock);
    return ret >= 0;
}

bool pl_swapchain_submit_frame(pl_swapchain sw)
{
    struct pl_sw_fns *impl = PL_PRIV(sw);
    pl_mutex_lock(&impl->lock);
    if (impl->active_fbos.num != 1) {
        pl_mutex_unlock(&impl->lock);
        PL_ERR(sw, "Trying to pl_swapchain_submit_frame without previous start_frame!");
        return false;
    }

    enum pl_swap_status ret = impl->present(sw, pl_present_params(
        .fbo = &impl->active_fbos.elem[0],
    ));
    impl->active_fbos.num = 0;
    pl_mutex_unlock(&impl->lock);
    return ret >= 0;
}

void pl_swapchain_swap_buffers(pl_swapchain sw)
{
    pl_swapchain_acquire(sw, pl_acquire_params(
        .timeout = UINT64_MAX,
    ));
}
