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

#pragma once

#include "common.h"
#include "pl_thread.h"

#include <libplacebo/swapchain.h>

// This struct must be the first member of the swapchains's priv struct. The
// `pl_swapchain` helpers will cast the priv struct to this struct!

#define SW_PFN(name) __typeof__(pl_swapchain_##name) *name
struct pl_sw_fns {
    // Internal state (use only inside swapchain.c)
    PL_ARRAY(pl_tex) active_fbos; // fbos acquired by the user
    pl_mutex lock; // also guards swapchain impl calls

    // Backwards compatibility state emulation
    struct pl_color_space hint;
    int last_w, last_h;

    // This destructor follows the same rules as `pl_gpu_fns`
    void (*destroy)(pl_swapchain sw);

    SW_PFN(acquire);
    SW_PFN(present); // implementation does not need to check/set fbo ptr
};

void pl_swapchain_init(pl_swapchain sw, const struct pl_sw_fns *impl);

#undef SW_PFN
