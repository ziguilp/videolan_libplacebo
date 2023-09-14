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

#ifndef LIBPLACEBO_SWAPCHAIN_H_
#define LIBPLACEBO_SWAPCHAIN_H_

#include <libplacebo/common.h>
#include <libplacebo/colorspace.h>
#include <libplacebo/gpu.h>

PL_API_BEGIN

// This abstraction represents a low-level interface to visible surfaces
// exposed by a graphics API (and accompanying GPU instance), allowing users to
// directly present frames to the screen (or window, typically). This is a
// sister API to gpu.h and follows the same convention w.r.t undefined behavior.
//
// Thread-safety: Safe
typedef const struct pl_swapchain_t {
    pl_log log;
    pl_gpu gpu;

    // Information about the swapchain implementation and limits
    struct pl_swapchain_limits {
        int max_latency;    // maximum frame latency, or 0 if unknown
        int max_active;     // maximum FBOs that can be acquired at once
        bool async_present; // present() is non-blocking

        // Swapchain dimensions are controlled entirely by the platform or
        // through external means, and cannot be set directly by the user.
        bool implicit_size;
    } limits;
} *pl_swapchain;

// Destroys this swapchain. May be used at any time, and may block until the
// completion of all outstanding rendering commands. The swapchain and any
// resources retrieved from it must not be used afterwards.
PL_API void pl_swapchain_destroy(pl_swapchain *sw);

enum pl_swap_status {
    PL_SWAP_OK = 0,

    // FBO was successfully acquired/presented but the frame may be in a
    // uboptimal state, as a result of e.g. delayed application of colorspace
    // changes, mismatch with the requested size, or other transient problems.
    // This can happen if the surface size is either controlled by external
    // mechanisms, or if there are other frames already acquired by the user
    // preventing the swapchain from being reconfigured internally.
    //
    // The user may wish to re-run this call with updated parameters if the
    // same frame if it is expected to remain on-screen for a duration of time.
    PL_SWAP_SUBOPTIMAL = 1,

    // The swapchain is invisible, stuck or otherwise in a non-presentable
    // state. Don't retry `pl_swapchain_acquire()` until some external event has
    // happened to change this fact. Never returned from pl_swapchain_present.
    PL_SWAP_ERR_NOT_READY = -1,

    // The time limit of `pl_acquire_params.timeout` was exceeded.
    PL_SWAP_ERR_TIMEOUT = -2,

    // Maximum number of frames requested at once. Present one (or more) before
    // continuing. (See `pl_swapchain_limits.max_active`)
    PL_SWAP_ERR_MAX_FRAMES = -3,

    // An FBO cannot be acquired without an explicit size being provided by
    // the user, such as is the case on platforms where there's no native way
    // for the application to query the backbuffer size.
    // (See `pl_swapchain_limits.implicit_size`)
    PL_SWAP_ERR_UNKNOWN_SIZE = -4,

    // The implementation was not able to present the frame, e.g. as a result
    // of it being rendered with a size that no longer matches the surface,
    // and the implementation being unable to compensate for the difference.
    //
    // This is a benign error and can generally be handled by simply
    // re-rendering the frame. Never returned from pl_swapchain_acquire.
    PL_SWAP_ERR_INCOMPATIBLE = -5,

    // An unknown severe platform error has occurred, such as the surface or
    // device being lost, OOM or otherwise failed. There is probably no way to
    // recover from this without recreating at least the pl_swapchain (on an
    // up-to-date surface), possibly the entire pl_gpu. The user should not
    // continue attempting to use this swapchain.
    //
    // This error can also occur as a result of API misuse/violation.
    PL_SWAP_ERR_INVALID = -6,
};

// The struct used to hold the results of `pl_swapchain_acquire()`
struct pl_swapchain_frame {
    // A texture representing the framebuffer users should use for rendering.
    // It's guaranteed that `fbo->params.renderable` and `fbo->params.blit_dst`
    // will be true, but no other guarantees are made - not even that
    // `fbo->params.format` is a real format.
    //
    // `fbo->params.w/h` may or may not match the size requested in
    // `pl_acquire_params.width/height`.
    pl_tex fbo;

    // If true, the user should assume that this framebuffer will be flipped
    // as a result of presenting it on-screen. If false, nothing special needs
    // to be done - but if true, users should flip the coordinate system of
    // the `pl_pass` that is rendering to this framebuffer.
    //
    // Note: Normally, libplacebo follows the convention that (0,0) represents
    // the top left of the image/screen. So when flipped is true, this means
    // (0,0) on this framebuffer gets displayed as the bottom left of the image.
    bool flipped;

    // Indicates the color representation this framebuffer will be interpreted
    // as by the host system / compositor / display, including the bit depth
    // and alpha handling (where available).
    struct pl_color_repr color_repr;
    struct pl_color_space color_space;
};

struct pl_acquire_params {
    // The acquired frame will be returned into this struct.
    //
    // If this is NULL, then no frame will be acquired, but the implementation
    // may still block until the time when a frame _may_ have been acquired
    // otherwise (see `pl_swapchain.limits.max_latency`). It may also perform
    // resizing or reconfiguration, if `hint` or `width/height` are set.
    struct pl_swapchain_frame *out_frame;

    // The maximum amount of time, in ns, to wait until the frame becomes
    // available. If 0, this function will return immediately.
    uint64_t timeout;

    // The width and height of the framebuffer to request, or 0. On supported
    // platforms, the swapchain will internally be reconfigured to match
    // these buffer dimensions, if possible. Otherwise, the values will
    // simply be ignored.
    //
    // On platforms without external size data being available, leaving
    // this as 0 will result in PL_ACQUIRE_ERR_UNKNOWN_SIZE.
    // (See also: `pl_swapchain_limits.implicit_size`)
    int width;
    int height;

    // The colorspace hint. If set, the swapchain may be reconfigured to try
    // and match the provided colorspace more closely. This may or may not
    // succeed - consult `pl_swapchain_frame.color_space`. (Optional)
    struct pl_color_space hint;
};

#define pl_acquire_params(...) (&(struct pl_acquire_params){ __VA_ARGS__ })

// Acquire an FBO from the swapchain, suitable for rendering. This function
// may also perform other reconfiguration tasks, e.g. recreating surfaces
// to account for changes in the target colorspace hint or surface size.
//
// Returns a nonnegative status code on success, or a negative error on
// failure.
PL_API enum pl_swap_status
pl_swapchain_acquire(pl_swapchain sw, const struct pl_acquire_params *params);

struct pl_present_params {
    // The FBO to present. This *must* be a texture obtained from
    // `pl_swapchain_acquire()`. Ownership will pass back to the swapchain, and
    // the pointer will be set back to NULL - even in the event of an error.
    //
    // If this points to NULL, `pl_swapchain_present` will return PL_PRESENT_OK
    // without doing anything.
    pl_tex *fbo;
};

#define pl_present_params(...) (&(struct pl_present_params){ __VA_ARGS__ })

// Presents a previously acquired FBO to the display. This will make it
// visible as soon as possible after this call returns. There is currently
// no way to delay presentation until a specific time - if that is desired,
// users should instead pl_gpu_flush() and manually sleep before calling
// this function at the desired presentation time.
//
// Returns a nonnegative status code if the frame was successfully presented,
// and a negative error code otherwise.
//
// Note: May or may not block. (See `pl_swapchain_limits.async_present`)
PL_API enum pl_swap_status
pl_swapchain_present(pl_swapchain sw, const struct pl_present_params *params);

// Deprecated (v1) swapchain interface

#define pl_swapchain_colors pl_color_space
PL_DEPRECATED PL_API int pl_swapchain_latency(pl_swapchain sw);
PL_DEPRECATED PL_API bool pl_swapchain_resize(pl_swapchain sw, int *w, int *h);
PL_DEPRECATED PL_API void pl_swapchain_colorspace_hint(pl_swapchain sw, const struct pl_color_space *csp);
PL_DEPRECATED PL_API bool pl_swapchain_start_frame(pl_swapchain sw, struct pl_swapchain_frame *out_frame);
PL_DEPRECATED PL_API bool pl_swapchain_submit_frame(pl_swapchain sw);
PL_DEPRECATED PL_API void pl_swapchain_swap_buffers(pl_swapchain sw);

PL_API_END

#endif // LIBPLACEBO_SWAPCHAIN_H_
