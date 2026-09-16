// nightvs_v2 CUDA kernels — fully on-GPU pipeline:
//   1. preprocess:  2K NVMM RGBA -> panel-RGBA-darkened (NVMM out) + work-RGB float NCHW (TRT in)
//                                + orig/dark Y histograms (work res)
//   2. extract_enh_y: TRT-out RGB float NCHW -> enh Y histogram
//   3. apply_lut:    panel-RGBA-darkened + Y-LUT -> panel-RGBA-final (Y-only tone-map + chroma boost)
//
// All buffers are CUDA device pointers; the NVMM output is an EGL-Interop'd
// region of the displayed canvas (no PCIe roundtrip).

#include <cuda_runtime.h>
#include <math.h>

extern "C" {

constexpr int HIST_BINS = 256;

// ─── Kernel 1: preprocess (parallel over PANEL pixels) ──────────────────────
// Writes a downsampled darkened RGBA into the top-left panel slot of the NVMM
// canvas, AND (for threads that land in the WORK box) writes the float NCHW
// Zero-DCE input + atomicAdd into Y histograms (for LUT algorithm) AND R/G/B
// histograms (for display).
__global__ void preprocess_kern(
    const unsigned char* __restrict__ src, int src_pitch,
    unsigned char* __restrict__ p1_rgba, int p1_pitch,
    float* __restrict__ trt_in,
    unsigned int* __restrict__ hist_orig_y,
    unsigned int* __restrict__ hist_dark_y,
    unsigned int* __restrict__ hist_orig_b,
    unsigned int* __restrict__ hist_orig_g,
    unsigned int* __restrict__ hist_orig_r,
    const unsigned char* __restrict__ dark_lut,
    int IN_W, int IN_H,
    int PANEL_W, int PANEL_H,
    int WORK_W, int WORK_H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= PANEL_W || y >= PANEL_H) return;

    // Sample input at panel position (nearest in-spirit; 2x integer scale for 2560->1280)
    int sx = min((int)((x + 0.5f) * IN_W / PANEL_W), IN_W - 1);
    int sy = min((int)((y + 0.5f) * IN_H / PANEL_H), IN_H - 1);
    int si = sy * src_pitch + sx * 4;
    unsigned char R = src[si+0], G = src[si+1], B = src[si+2];
    unsigned char dR = dark_lut[R], dG = dark_lut[G], dB = dark_lut[B];

    // Write to P1 (darkened RGBA in NVMM canvas top-left slot)
    int dp = y * p1_pitch + x * 4;
    p1_rgba[dp+0] = dR; p1_rgba[dp+1] = dG; p1_rgba[dp+2] = dB; p1_rgba[dp+3] = 255;

    // Only the (WORK_W × WORK_H) sub-block contributes to TRT input + histograms.
    if (x < WORK_W && y < WORK_H) {
        int wsx = min((int)((x + 0.5f) * IN_W / WORK_W), IN_W - 1);
        int wsy = min((int)((y + 0.5f) * IN_H / WORK_H), IN_H - 1);
        int wsi = wsy * src_pitch + wsx * 4;
        unsigned char wR = src[wsi+0], wG = src[wsi+1], wB = src[wsi+2];
        unsigned char wdR = dark_lut[wR], wdG = dark_lut[wG], wdB = dark_lut[wB];

        int wi = y * WORK_W + x;
        trt_in[0*WORK_H*WORK_W + wi] = wdR / 255.0f;     // R
        trt_in[1*WORK_H*WORK_W + wi] = wdG / 255.0f;     // G
        trt_in[2*WORK_H*WORK_W + wi] = wdB / 255.0f;     // B

        unsigned char orig_y = (unsigned char)(0.299f*wR  + 0.587f*wG  + 0.114f*wB  + 0.5f);
        unsigned char dark_y = (unsigned char)(0.299f*wdR + 0.587f*wdG + 0.114f*wdB + 0.5f);
        atomicAdd(&hist_orig_y[orig_y], 1u);
        atomicAdd(&hist_dark_y[dark_y], 1u);
        atomicAdd(&hist_orig_b[wB], 1u);
        atomicAdd(&hist_orig_g[wG], 1u);
        atomicAdd(&hist_orig_r[wR], 1u);
    }
}

// ─── Kernel 1b: compute_p3_rgb_hist ─────────────────────────────────────────
// Samples the P3 panel RGBA at WORK resolution and accumulates per-channel histograms.
__global__ void compute_p3_rgb_hist_kern(
    const unsigned char* __restrict__ p3_rgba, int p3_pitch,
    unsigned int* __restrict__ hist_b,
    unsigned int* __restrict__ hist_g,
    unsigned int* __restrict__ hist_r,
    int PANEL_W, int PANEL_H, int WORK_W, int WORK_H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= WORK_W || y >= WORK_H) return;
    int sx = min((int)((x + 0.5f) * PANEL_W / WORK_W), PANEL_W - 1);
    int sy = min((int)((y + 0.5f) * PANEL_H / WORK_H), PANEL_H - 1);
    int si = sy * p3_pitch + sx * 4;
    atomicAdd(&hist_r[p3_rgba[si+0]], 1u);
    atomicAdd(&hist_g[p3_rgba[si+1]], 1u);
    atomicAdd(&hist_b[p3_rgba[si+2]], 1u);
}

// ─── Kernel 2: extract_enh_y (parallel over WORK pixels) ────────────────────
// Reads Zero-DCE NCHW float output and computes the enhanced Y histogram.
__global__ void extract_enh_y_kern(
    const float* __restrict__ trt_out,
    unsigned int* __restrict__ hist_enh_y,
    int WORK_W, int WORK_H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= WORK_W || y >= WORK_H) return;
    int i = y * WORK_W + x;
    float r = fminf(fmaxf(trt_out[0*WORK_H*WORK_W + i], 0.0f), 1.0f);
    float g = fminf(fmaxf(trt_out[1*WORK_H*WORK_W + i], 0.0f), 1.0f);
    float b = fminf(fmaxf(trt_out[2*WORK_H*WORK_W + i], 0.0f), 1.0f);
    int Y = min(max((int)((0.299f*r + 0.587f*g + 0.114f*b) * 255.0f + 0.5f), 0), 255);
    atomicAdd(&hist_enh_y[Y], 1u);
}

// ─── Kernel 3: apply_lut_to_panel ──────────────────────────────────────────
// Reads the darkened panel RGBA from the NVMM canvas (top-left slot), applies
// the per-pixel Y-LUT (preserves Cr/Cb hue/saturation), and writes the result
// to the NVMM canvas top-right slot. Y CLAHE/dehaze and chroma boost folded in.
__global__ void apply_lut_panel_kern(
    const unsigned char* __restrict__ p1_rgba, int p1_pitch,
    unsigned char* __restrict__ p3_rgba, int p3_pitch,
    const unsigned char* __restrict__ tone_lut_y,
    int PANEL_W, int PANEL_H,
    float chroma_boost)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= PANEL_W || y >= PANEL_H) return;

    int sp = y * p1_pitch + x * 4;
    unsigned char R = p1_rgba[sp+0], G = p1_rgba[sp+1], B = p1_rgba[sp+2];

    // BGR→YCrCb (we store RGB but math is the same for Y/Cr/Cb)
    float fr = R, fg = G, fb = B;
    float Y  =      0.299f*fr +  0.587f*fg +  0.114f*fb;
    float Cr = 128 + 0.500f*fr -  0.4187f*fg - 0.0813f*fb;  // approx ITU-R BT.601
    float Cb = 128 - 0.1687f*fr - 0.3313f*fg + 0.500f*fb;

    int Yi  = min(max((int)(Y + 0.5f), 0), 255);
    int newY = tone_lut_y[Yi];
    // Full chroma boost is useful in shadows, but in highlights it can push an
    // RGB channel into a hard clip even when Y itself is below 255.  Fade the
    // extra saturation out smoothly above Y=150.
    float highlight = fminf(fmaxf((newY - 150.0f) / 70.0f, 0.0f), 1.0f);
    highlight = highlight * highlight * (3.0f - 2.0f * highlight);
    float adaptive_chroma = 1.0f + (chroma_boost - 1.0f) * (1.0f - highlight);
    float Cr2 = (Cr - 128.0f) * adaptive_chroma + 128.0f;
    float Cb2 = (Cb - 128.0f) * adaptive_chroma + 128.0f;
    Cr2 = fminf(fmaxf(Cr2, 0.0f), 255.0f);
    Cb2 = fminf(fmaxf(Cb2, 0.0f), 255.0f);

    // YCrCb → RGB
    float yf = (float)newY;
    float dr =                         1.402f   * (Cr2 - 128.0f);
    float dg = -0.34414f * (Cb2 - 128.0f) - 0.71414f * (Cr2 - 128.0f);
    float db =  1.772f   * (Cb2 - 128.0f);

    // Compress chroma around the mapped luminance instead of clipping RGB
    // channels independently.  This retains highlight luminance/texture and
    // leaves a small display headroom up to code value 240.
    constexpr float white_headroom = 240.0f;
    float gamut_scale = 1.0f;
    if (dr > 0.0f) gamut_scale = fminf(gamut_scale, (white_headroom - yf) / dr);
    else if (dr < 0.0f) gamut_scale = fminf(gamut_scale, yf / -dr);
    if (dg > 0.0f) gamut_scale = fminf(gamut_scale, (white_headroom - yf) / dg);
    else if (dg < 0.0f) gamut_scale = fminf(gamut_scale, yf / -dg);
    if (db > 0.0f) gamut_scale = fminf(gamut_scale, (white_headroom - yf) / db);
    else if (db < 0.0f) gamut_scale = fminf(gamut_scale, yf / -db);
    gamut_scale = fminf(fmaxf(gamut_scale, 0.0f), 1.0f);

    float r2 = yf + dr * gamut_scale;
    float g2 = yf + dg * gamut_scale;
    float b2 = yf + db * gamut_scale;

    // Demo-range limiter: raise the black floor by 10% and lower the white
    // ceiling by 20% in total (an additional 10% reduction from the previous
    // setting), producing an output range of about [26, 204].
    constexpr float range_floor = 25.5f;
    constexpr float range_scale = 0.70f;
    r2 = range_floor + range_scale * r2;
    g2 = range_floor + range_scale * g2;
    b2 = range_floor + range_scale * b2;

    int dp = y * p3_pitch + x * 4;
    p3_rgba[dp+0] = (unsigned char)fminf(fmaxf(r2 + 0.5f, 0.0f), 255.0f);
    p3_rgba[dp+1] = (unsigned char)fminf(fmaxf(g2 + 0.5f, 0.0f), 255.0f);
    p3_rgba[dp+2] = (unsigned char)fminf(fmaxf(b2 + 0.5f, 0.0f), 255.0f);
    p3_rgba[dp+3] = 255;
}

// ─── Kernel 4: blit_hist_canvas ────────────────────────────────────────────
// Copies a CPU-rendered RGBA histogram canvas (uploaded to device) into a
// region of the output NVMM. Used for the bottom strip (2 hist panels).
__global__ void blit_kern(
    const unsigned char* __restrict__ src, int src_pitch,
    unsigned char* __restrict__ dst, int dst_pitch,
    int W, int H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int sp = y * src_pitch + x * 4;
    int dp = y * dst_pitch + x * 4;
    dst[dp+0] = src[sp+0];
    dst[dp+1] = src[sp+1];
    dst[dp+2] = src[sp+2];
    dst[dp+3] = 255;
}

// ─── Kernel 5: render_hist (fills a region of NVMM canvas with a histogram bar plot) ─
__global__ void render_hist_kern(
    const unsigned int* __restrict__ hist,
    unsigned int max_count,
    unsigned char* __restrict__ dst, int dst_pitch,
    int X0, int Y0, int W, int H,
    unsigned char cr, unsigned char cg, unsigned char cb)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    // Background: dark gray
    unsigned char r = 18, g = 18, b = 18;

    // Inner-margin grid lines (3 horizontal + 3 vertical at quartiles)
    const int MARGIN = 16;
    const int title_h = 30;
    int px = x - MARGIN;
    int py = y - MARGIN;
    int plot_w = W - 2 * MARGIN;
    int plot_h = H - 2 * MARGIN - title_h;
    bool in_plot = (px >= 0 && py >= 0 && px < plot_w && py < plot_h);

    if (in_plot) {
        // Gridlines (subtle)
        if ((py == plot_h / 4) || (py == plot_h / 2) || (py == 3 * plot_h / 4))
            { r = 40; g = 40; b = 40; }
        if ((px == plot_w / 4) || (px == plot_w / 2) || (px == 3 * plot_w / 4))
            { r = 40; g = 40; b = 40; }

        // Bar height for this x: bin = px * 256 / plot_w
        int bin = px * 256 / plot_w;
        if (bin > 255) bin = 255;
        unsigned int c = hist[bin];
        int bar_top = plot_h - (int)((unsigned long long)c * plot_h / (max_count ? max_count : 1u));
        if (py >= bar_top) {
            // Filled bar in channel color (semi-saturated)
            r = cr; g = cg; b = cb;
        }
        // Outline: border
        if (px == 0 || px == plot_w - 1 || py == 0 || py == plot_h - 1) {
            r = 90; g = 90; b = 90;
        }
    }

    int dp = (Y0 + y) * dst_pitch + (X0 + x) * 4;
    dst[dp+0] = r; dst[dp+1] = g; dst[dp+2] = b; dst[dp+3] = 255;
}

void launch_render_hist(
    const unsigned int* hist, unsigned int max_count,
    unsigned char* dst, int dst_pitch,
    int X0, int Y0, int W, int H,
    unsigned char cr, unsigned char cg, unsigned char cb,
    cudaStream_t s)
{
    dim3 blk(16,16), grd((W+15)/16, (H+15)/16);
    render_hist_kern<<<grd, blk, 0, s>>>(hist, max_count, dst, dst_pitch,
                                          X0, Y0, W, H, cr, cg, cb);
}

// ─── Kernel 6: render_hist_rgb — three overlaid KDE-smoothed curves ────────
// We treat the 256-bin histogram as samples of an underlying density and
// reconstruct a smooth curve via gaussian kernel smoothing (σ≈1.5 bins).
// For each pixel column px we evaluate the smoothed density at the fractional
// bin position bin_f = px * 256 / plot_w, so consecutive columns produce
// continuously-varying y values even when they share the same integer bin.
__device__ inline float kde_value(const unsigned int* __restrict__ h, float bin_f)
{
    // σ = 1.5 bins → window of ±4 covers > 99% of weight
    const float TWOSIG2 = 2.0f * 1.5f * 1.5f;  // 4.5
    int b_lo = (int)floorf(bin_f) - 4;  if (b_lo < 0)   b_lo = 0;
    int b_hi = (int)floorf(bin_f) + 5;  if (b_hi > 255) b_hi = 255;
    float vsum = 0.0f, wsum = 0.0f;
    for (int b = b_lo; b <= b_hi; b++) {
        float d = (float)b - bin_f;
        float w = expf(-d * d / TWOSIG2);
        vsum += w * (float)h[b];
        wsum += w;
    }
    return wsum > 0.0f ? vsum / wsum : 0.0f;
}

__global__ void render_hist_rgb_kern(
    const unsigned int* __restrict__ hist_b,
    const unsigned int* __restrict__ hist_g,
    const unsigned int* __restrict__ hist_r,
    float max_count_f,
    unsigned char* __restrict__ dst, int dst_pitch,
    int X0, int Y0, int W, int H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    unsigned char r = 14, g = 14, b = 14;
    const int MARGIN = 14;
    const int title_h = 22;
    int px = x - MARGIN;
    int py = y - MARGIN;
    int plot_w = W - 2 * MARGIN;
    int plot_h = H - 2 * MARGIN - title_h;

    if (px >= 0 && py >= 0 && px < plot_w && py < plot_h) {
        // gridlines
        if ((py == plot_h / 4) || (py == plot_h / 2) || (py == 3 * plot_h / 4))
            { r = 36; g = 36; b = 36; }
        if ((px == plot_w / 4) || (px == plot_w / 2) || (px == 3 * plot_w / 4))
            { r = 36; g = 36; b = 36; }

        float mc = max_count_f > 0.0f ? max_count_f : 1.0f;
        float bin_f0 = ((float)px       + 0.5f) * 256.0f / plot_w;
        float bin_f1 = ((float)(px + 1) + 0.5f) * 256.0f / plot_w;

        float vb0 = kde_value(hist_b, bin_f0), vb1 = kde_value(hist_b, bin_f1);
        float vg0 = kde_value(hist_g, bin_f0), vg1 = kde_value(hist_g, bin_f1);
        float vr0 = kde_value(hist_r, bin_f0), vr1 = kde_value(hist_r, bin_f1);

        int by0 = plot_h - (int)(vb0 * plot_h / mc + 0.5f);
        int by1 = plot_h - (int)(vb1 * plot_h / mc + 0.5f);
        int gy0 = plot_h - (int)(vg0 * plot_h / mc + 0.5f);
        int gy1 = plot_h - (int)(vg1 * plot_h / mc + 0.5f);
        int ry0 = plot_h - (int)(vr0 * plot_h / mc + 0.5f);
        int ry1 = plot_h - (int)(vr1 * plot_h / mc + 0.5f);

        int by_lo = min(by0, by1), by_hi = max(by0, by1);
        int gy_lo = min(gy0, gy1), gy_hi = max(gy0, gy1);
        int ry_lo = min(ry0, ry1), ry_hi = max(ry0, ry1);

        const int t = 1;  // half-thickness around the connected segment
        // Order: draw B first, then G, then R so R wins overlaps (typical look)
        if (py >= by_lo - t && py <= by_hi + t) { r = 64;  g = 96;  b = 255; }
        if (py >= gy_lo - t && py <= gy_hi + t) { r = 64;  g = 255; b = 96;  }
        if (py >= ry_lo - t && py <= ry_hi + t) { r = 255; g = 96;  b = 64;  }

        // border
        if (px == 0 || px == plot_w - 1 || py == 0 || py == plot_h - 1) {
            r = 90; g = 90; b = 90;
        }
    }

    int dp = (Y0 + y) * dst_pitch + (X0 + x) * 4;
    dst[dp+0] = r; dst[dp+1] = g; dst[dp+2] = b; dst[dp+3] = 255;
}

void launch_render_hist_rgb(
    const unsigned int* hist_b, const unsigned int* hist_g, const unsigned int* hist_r,
    float max_count_f,
    unsigned char* dst, int dst_pitch,
    int X0, int Y0, int W, int H, cudaStream_t s)
{
    dim3 blk(16,16), grd((W+15)/16, (H+15)/16);
    render_hist_rgb_kern<<<grd, blk, 0, s>>>(hist_b, hist_g, hist_r, max_count_f,
                                              dst, dst_pitch, X0, Y0, W, H);
}

// ─── Launchers ─────────────────────────────────────────────────────────────
void launch_preprocess(
    const unsigned char* src, int src_pitch,
    unsigned char* p1_rgba, int p1_pitch,
    float* trt_in,
    unsigned int* hist_orig_y, unsigned int* hist_dark_y,
    unsigned int* hist_orig_b, unsigned int* hist_orig_g, unsigned int* hist_orig_r,
    const unsigned char* dark_lut,
    int IN_W, int IN_H, int PANEL_W, int PANEL_H, int WORK_W, int WORK_H,
    cudaStream_t s)
{
    dim3 blk(16,16), grd((PANEL_W+15)/16, (PANEL_H+15)/16);
    preprocess_kern<<<grd, blk, 0, s>>>(
        src, src_pitch, p1_rgba, p1_pitch, trt_in,
        hist_orig_y, hist_dark_y, hist_orig_b, hist_orig_g, hist_orig_r,
        dark_lut, IN_W, IN_H, PANEL_W, PANEL_H, WORK_W, WORK_H);
}

void launch_compute_p3_rgb_hist(
    const unsigned char* p3_rgba, int p3_pitch,
    unsigned int* hist_b, unsigned int* hist_g, unsigned int* hist_r,
    int PANEL_W, int PANEL_H, int WORK_W, int WORK_H, cudaStream_t s)
{
    dim3 blk(16,16), grd((WORK_W+15)/16, (WORK_H+15)/16);
    compute_p3_rgb_hist_kern<<<grd, blk, 0, s>>>(
        p3_rgba, p3_pitch, hist_b, hist_g, hist_r,
        PANEL_W, PANEL_H, WORK_W, WORK_H);
}

void launch_extract_enh_y(
    const float* trt_out, unsigned int* hist_enh_y,
    int WORK_W, int WORK_H, cudaStream_t s)
{
    dim3 blk(16,16), grd((WORK_W+15)/16, (WORK_H+15)/16);
    extract_enh_y_kern<<<grd, blk, 0, s>>>(trt_out, hist_enh_y, WORK_W, WORK_H);
}

void launch_apply_lut_panel(
    const unsigned char* p1_rgba, int p1_pitch,
    unsigned char* p3_rgba, int p3_pitch,
    const unsigned char* tone_lut_y,
    int PANEL_W, int PANEL_H, float chroma_boost,
    cudaStream_t s)
{
    dim3 blk(16,16), grd((PANEL_W+15)/16, (PANEL_H+15)/16);
    apply_lut_panel_kern<<<grd, blk, 0, s>>>(
        p1_rgba, p1_pitch, p3_rgba, p3_pitch, tone_lut_y,
        PANEL_W, PANEL_H, chroma_boost);
}

void launch_blit(
    const unsigned char* src, int src_pitch,
    unsigned char* dst, int dst_pitch,
    int W, int H, cudaStream_t s)
{
    dim3 blk(16,16), grd((W+15)/16, (H+15)/16);
    blit_kern<<<grd, blk, 0, s>>>(src, src_pitch, dst, dst_pitch, W, H);
}

}  // extern "C"
