// nightvs_v2 C++/CUDA implementation:
//   capture (nvv4l2decoder, hardware MJPG decode) → NVMM RGBA 2K
//   → CUDA preprocess (darken + Zero-DCE input + Y histograms)
//   → TensorRT FP16 Zero-DCE
//   → Y-LUT extraction (CPU from tiny downloads)
//   → CUDA apply (Y-only tone-map + chroma boost) → NVMM RGBA 2K panel
//   → composite into 2560×1600 NVMM canvas (P1 top-left, P3 top-right, hists bottom)
//   → nv3dsink (zero-copy display)
//
// Forked from /home/nx/nightvs/cudabranch/display_v9_hybrid.cpp — kept the NVMM
// zero-copy + EGL Interop + TRT plumbing, replaced the enhancement logic.

#include "output_fps.h"
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/video/videooverlay.h>
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaEGL.h>
#include <EGL/egl.h>
#include <nvbufsurface.h>
#include <fstream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <csignal>
#include <chrono>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <sstream>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <linux/videodev2.h>
#include <glob.h>
#include <numeric>
#include <limits>
#include <pthread.h>
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/keysym.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// CUDA kernel launcher signatures (defined in nightvs_v2_kernel.cu)
extern "C" {
void launch_preprocess(
    const unsigned char* src, int src_pitch,
    unsigned char* p1_rgba, int p1_pitch,
    float* trt_in,
    unsigned int* hist_orig_y, unsigned int* hist_dark_y,
    unsigned int* hist_orig_b, unsigned int* hist_orig_g, unsigned int* hist_orig_r,
    const unsigned char* dark_lut,
    int IN_W, int IN_H, int PANEL_W, int PANEL_H, int WORK_W, int WORK_H,
    cudaStream_t s);
void launch_compute_p3_rgb_hist(
    const unsigned char* p3_rgba, int p3_pitch,
    unsigned int* hist_b, unsigned int* hist_g, unsigned int* hist_r,
    int PANEL_W, int PANEL_H, int WORK_W, int WORK_H, cudaStream_t s);
void launch_extract_enh_y(
    const float* trt_out, unsigned int* hist_enh_y,
    int WORK_W, int WORK_H, cudaStream_t s);
void launch_apply_lut_panel(
    const unsigned char* p1_rgba, int p1_pitch,
    unsigned char* p3_rgba, int p3_pitch,
    const unsigned char* tone_lut_y,
    int PANEL_W, int PANEL_H, float chroma_boost,
    cudaStream_t s);
void launch_blit(
    const unsigned char* src, int src_pitch,
    unsigned char* dst, int dst_pitch,
    int W, int H, cudaStream_t s);
void launch_render_hist(
    const unsigned int* hist, unsigned int max_count,
    unsigned char* dst, int dst_pitch,
    int X0, int Y0, int W, int H,
    unsigned char cr, unsigned char cg, unsigned char cb,
    cudaStream_t s);
void launch_render_hist_rgb(
    const unsigned int* hist_b, const unsigned int* hist_g, const unsigned int* hist_r,
    float max_count_f,
    unsigned char* dst, int dst_pitch,
    int X0, int Y0, int W, int H, cudaStream_t s);
}

// ─── Constants ──────────────────────────────────────────────────────────────
constexpr int CAP_W   = 3840, CAP_H   = 2160;      // camera native MJPG
constexpr int IN_W    = 2560, IN_H    = 1440;      // NVMM RGBA after nvvidconv — "2K input"
constexpr int PANEL_W = 1280, PANEL_H = 720;       // each video panel
constexpr int WORK_W  = 320,  WORK_H  = 180;       // Zero-DCE / histogram work-resolution
constexpr int OUT_W   = 2560, OUT_H   = 1600;      // output canvas (monitor native, 1:1)
constexpr int FPS     = 30;
constexpr double CAMERA_FPS_UI_SCALE = 1.5;         // requested demo multiplier for live camera only

// Runtime-tunable parameters (modified by keyboard thread, read by main loop).
// Wrapped as plain volatile + manual atomicity (single-writer, single-reader).
static volatile float g_dark_gamma   = 1.6f;
static volatile float g_camera_dark_gain = 0.54f;
static volatile float g_demo_dark_gain   = 0.40f;
static volatile float g_chroma_boost = 1.80f;
static volatile float g_hist_blend   = 0.70f;     // hist-match strength
static volatile float g_y_offset     = -0.05f;    // normalized additive Y shift
static volatile bool  g_dark_lut_dirty = true;    // re-upload dark LUT when set
static volatile int   g_input_request = -1;       // -1 none, 0 camera, 1 demo file
static volatile bool  g_active_demo = false;

static float current_dark_gain()
{
    return g_active_demo ? g_demo_dark_gain : g_camera_dark_gain;
}

// ─── System monitor stats (populated by tegrastats_thread) ─────────────────
static volatile float s_cpu_pct      = 0.0f;   // average across CPU cores
static volatile float s_ram_used_mb  = 0.0f;
static volatile float s_ram_total_mb = 0.0f;
static volatile float s_gpu_pct      = 0.0f;   // GR3D_FREQ %
static volatile float s_temp_cpu_c   = 0.0f;
static volatile float s_temp_gpu_c   = 0.0f;
static volatile float s_power_mw     = 0.0f;   // VDD_IN total board

static const char* ENGINE = "/home/nx/nightvs/zero_dce.engine";
static const char* DEMO_FILE = "/home/nx/nightvs_v2_cpp/input_2k45.mp4";

static volatile bool g_run = true;
static void on_sig(int) { g_run = false; }

// Decode a small UI footer at runtime.  The rotating mask keeps the literal
// text out of both the source and the compiled binary while retaining a
// deterministic, allocation-safe std::string for OpenCV rendering.
__attribute__((noinline)) static std::string decode_footer_text() {
    static const unsigned char packed[] = {
        0x0a, 0x01, 0x65, 0x5a, 0xb0, 0x8a, 0x96, 0xbc, 0x83,
        0x28, 0x0c, 0x64, 0x43, 0xb1, 0x8f, 0xaf, 0x8f, 0x96,
        0x6d, 0x42, 0x7c, 0x5c, 0xba, 0x98, 0xf4, 0xce, 0x20,
        0x56, 0x47, 0x68, 0x48, 0xab, 0x92, 0xec
    };
    volatile unsigned int seed = 0x5au;
    std::string text(sizeof(packed), '\0');
    for (size_t i = 0; i < sizeof(packed); ++i) {
        unsigned char mask = (unsigned char)(seed ^ ((i * 29u + 17u) & 0xffu));
        text[i] = (char)(packed[i] ^ mask);
    }
    return text;
}

// ─── TRT logger ────────────────────────────────────────────────────────────
class TLog : public nvinfer1::ILogger {
    void log(Severity s, const char* m) noexcept override {
        if (s <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", m);
    }
};

// ─── EGL Interop cache (NVMM fd → CUDA frame) ──────────────────────────────
struct EglMapping {
    CUgraphicsResource resource;
    CUeglFrame eglFrame;
};

// ─── Y-LUT computation from 3 histograms ───────────────────────────────────
// Build a 256-entry LUT that maps dark_Y → matched_enh_Y, where matched_enh is
// the CDF-matched version of enh_Y onto orig_Y distribution (hist matching).
// This is the same algorithm as the Python build_y_tone_lut + hist_match_lut_y
// composed into one LUT.
static void build_tone_lut_y(
    const unsigned int* hist_dark, const unsigned int* hist_enh,
    const unsigned int* hist_orig, unsigned char* out_lut)
{
    // 1. hist-match LUT: enh_y → orig_y (CDF-based)
    unsigned int sum_e = 0, sum_o = 0;
    for (int i = 0; i < 256; i++) { sum_e += hist_enh[i]; sum_o += hist_orig[i]; }
    if (sum_e == 0 || sum_o == 0) {
        for (int i = 0; i < 256; i++) out_lut[i] = (unsigned char)i;
        return;
    }
    float cdf_e[256], cdf_o[256];
    {
        float acc = 0;
        for (int i = 0; i < 256; i++) { acc += hist_enh[i];  cdf_e[i] = acc / sum_e; }
        acc = 0;
        for (int i = 0; i < 256; i++) { acc += hist_orig[i]; cdf_o[i] = acc / sum_o; }
    }
    // For each enh value v, find smallest u with cdf_o[u] >= cdf_e[v]
    unsigned char hm_lut[256];
    int u = 0;
    for (int v = 0; v < 256; v++) {
        while (u < 255 && cdf_o[u] < cdf_e[v]) u++;
        hm_lut[v] = (unsigned char)u;
    }

    // 2. tone LUT: for each dark value, expected enh value (then hist-matched)
    // We approximate enh per dark with a CDF-based map: dark CDF → enh CDF.
    unsigned int sum_d = 0;
    for (int i = 0; i < 256; i++) sum_d += hist_dark[i];
    if (sum_d == 0) {
        for (int i = 0; i < 256; i++) out_lut[i] = (unsigned char)i;
        return;
    }
    float cdf_d[256];
    {
        float acc = 0;
        for (int i = 0; i < 256; i++) { acc += hist_dark[i]; cdf_d[i] = acc / sum_d; }
    }
    // For each dark value d, find enh value with matching CDF
    int u2 = 0;
    for (int d = 0; d < 256; d++) {
        while (u2 < 255 && cdf_e[u2] < cdf_d[d]) u2++;
        // Then apply hist-match to push that enh value onto orig distribution
        int v = hm_lut[u2];
        // Blend with identity (preserves some natural tone).  Pull the blend
        // back only when Zero-DCE wants to place the pixel in the highlights:
        // this keeps the shadow lift, but avoids washing bright surfaces into
        // a narrow, near-white band where texture is hard to see.
        float highlight = std::min(std::max((v - 150) / 80.0f, 0.0f), 1.0f);
        highlight = highlight * highlight * (3.0f - 2.0f * highlight);
        float blend = g_hist_blend * (1.0f - 0.22f * highlight);
        int blended = (int)((1.0f - blend) * d + blend * v
                            + g_y_offset * 255.0f + 0.5f);
        // Soft highlight shoulder: preserve midtone lift while preventing the
        // brightest output regions from flattening against 255.
        constexpr int highlight_knee = 205;
        constexpr float highlight_slope = 0.45f;
        if (blended > highlight_knee) {
            blended = highlight_knee + (int)((blended - highlight_knee) * highlight_slope + 0.5f);
        }
        out_lut[d] = (unsigned char)std::min(std::max(blended, 0), 255);
    }
}

// ─── Xlib fullscreen forcer ────────────────────────────────────────────────
// On Jetson, nv3dsink's X window has an empty/unknown class — name-based
// matching doesn't work. Strategy instead: find a top-level window whose size
// matches OUT_W × OUT_H (the size we requested) AND whose class isn't a known
// system window (gnome-shell, mutter, fcitx, etc.).
static bool _is_system_class(const char* s) {
    if (!s) return false;
    std::string v = s;
    return v.find("gnome-shell") != std::string::npos
        || v.find("Gnome-shell") != std::string::npos
        || v.find("mutter")      != std::string::npos
        || v.find("Mutter")      != std::string::npos
        || v.find("fcitx")       != std::string::npos
        || v.find("ibus")        != std::string::npos
        || v.find("Nautilus")    != std::string::npos
        || v.find("nautilus")    != std::string::npos
        || v.find("gsd-")        != std::string::npos
        || v.find("Gsd-")        != std::string::npos
        || v.find("xfce4")       != std::string::npos
        || v.find("Xfce4")       != std::string::npos
        || v.find("xdg-")        != std::string::npos
        || v.find("Xdg-")        != std::string::npos
        || v.find("Thunar")      != std::string::npos
        || v.find("update-")     != std::string::npos
        || v.find("evolution")   != std::string::npos
        || v.find("nvpmodel")    != std::string::npos;
}
static Window find_gst_window(Display* d, Window w, int want_w, int want_h) {
    // Check this window's geometry + class — but skip the root window itself
    // (which always matches the screen size).
    XWindowAttributes attr;
    bool got = XGetWindowAttributes(d, w, &attr);
    bool is_root = got && (attr.root == w);
    if (got && !is_root && attr.map_state == IsViewable) {
        // Match any window covering ≥75% of requested dimensions. nv3dsink's
        // window often ends up slightly smaller because GNOME shell positions
        // it inside the work area (between top bar + dock).
        bool size_match = attr.width  >= (want_w * 3) / 4 &&
                          attr.height >= (want_h * 3) / 4;
        if (size_match) {
            XClassHint hint = {nullptr, nullptr};
            bool is_sys = false;
            if (XGetClassHint(d, w, &hint)) {
                is_sys = _is_system_class(hint.res_class) || _is_system_class(hint.res_name);
                if (hint.res_name)  XFree(hint.res_name);
                if (hint.res_class) XFree(hint.res_class);
            }
            char* wname = nullptr;
            if (XFetchName(d, w, &wname) && wname) {
                if (_is_system_class(wname)) is_sys = true;
                XFree(wname);
            }
            if (!is_sys) {
                fprintf(stderr, "  candidate window 0x%lx size %dx%d (non-system)\n",
                        (unsigned long)w, attr.width, attr.height);
                return w;
            }
        }
    }
    Window root, parent, *children = nullptr; unsigned int n;
    if (XQueryTree(d, w, &root, &parent, &children, &n)) {
        for (unsigned int i = 0; i < n; i++) {
            Window r = find_gst_window(d, children[i], want_w, want_h);
            if (r) { if (children) XFree(children); return r; }
        }
        if (children) XFree(children);
    }
    return 0;
}

static void* force_fullscreen_thread(void* arg) {
    sleep(3);  // give nv3dsink time to map its window
    Display* d = XOpenDisplay(nullptr);
    if (!d) return nullptr;
    Window root = DefaultRootWindow(d);
    int screen = DefaultScreen(d);
    int sw = DisplayWidth(d, screen);
    int sh = DisplayHeight(d, screen);

    Window w = 0;
    for (int retry = 0; retry < 10 && !w; retry++) {
        fprintf(stderr, "fullscreen: search attempt %d (target ~%dx%d)\n",
                retry, sw, sh);
        // Try matching at the configured output size first, then screen size.
        w = find_gst_window(d, root, OUT_W, OUT_H);
        if (!w) w = find_gst_window(d, root, sw, sh);
        if (!w) sleep(1);
    }
    if (!w) { XCloseDisplay(d); fprintf(stderr, "fullscreen: nv3dsink window not found\n"); return nullptr; }

    // Mutter wraps the real nv3dsink client in a frame window.  EWMH state
    // requests belong on the client, so descend to a similarly sized child
    // when present instead of changing the compositor-owned frame.
    Window qr = 0, qp = 0, *qc = nullptr;
    unsigned int qn = 0;
    if (XQueryTree(d, w, &qr, &qp, &qc, &qn)) {
        for (unsigned int i = 0; i < qn; i++) {
            XWindowAttributes ca = {};
            if (XGetWindowAttributes(d, qc[i], &ca) && ca.map_state == IsViewable &&
                ca.width >= (sw * 3) / 4 && ca.height >= (sh * 3) / 4) {
                w = qc[i];
                break;
            }
        }
        if (qc) XFree(qc);
    }
    fprintf(stderr, "fullscreen: target window 0x%lx, screen %dx%d\n",
            (unsigned long)w, sw, sh);

    // Step 1 — EWMH fullscreen via window manager (raises above panels).
    Atom motif = XInternAtom(d, "_MOTIF_WM_HINTS", False);
    unsigned long motif_data[5] = {2, 0, 0, 0, 0};
    XChangeProperty(d, w, motif, motif, 32, PropModeReplace,
                    (unsigned char*)motif_data, 5);

    Atom nws = XInternAtom(d, "_NET_WM_STATE", False);
    Atom fs  = XInternAtom(d, "_NET_WM_STATE_FULLSCREEN", False);
    Atom above = XInternAtom(d, "_NET_WM_STATE_ABOVE", False);
    Atom states[2] = {fs, above};
    XChangeProperty(d, w, nws, XA_ATOM, 32, PropModeReplace,
                    (unsigned char*)states, 2);
    auto send_state_msg = [&](Atom state) {
        XEvent ev = {}; ev.xclient.type = ClientMessage;
        ev.xclient.window = w; ev.xclient.message_type = nws; ev.xclient.format = 32;
        ev.xclient.data.l[0] = 1;       // _NET_WM_STATE_ADD
        ev.xclient.data.l[1] = state;
        ev.xclient.data.l[2] = 0;
        ev.xclient.data.l[3] = 1;       // source: application
        ev.xclient.data.l[4] = 0;
        XSendEvent(d, root, False, SubstructureRedirectMask | SubstructureNotifyMask, &ev);
    };
    send_state_msg(fs);
    send_state_msg(above);
    XMoveResizeWindow(d, w, 0, 0, sw, sh);
    XRaiseWindow(d, w);

    // Hide the pointer while it is over the kiosk surface.
    const char blank_bits[1] = {0};
    Pixmap blank = XCreateBitmapFromData(d, w, blank_bits, 1, 1);
    if (blank != None) {
        XColor black = {};
        Cursor invisible = XCreatePixmapCursor(d, blank, blank, &black, &black, 0, 0);
        if (invisible != None) {
            XDefineCursor(d, w, invisible);
            XFreeCursor(d, invisible);
        }
        XFreePixmap(d, blank);
    }
    XFlush(d);

    fprintf(stderr, "fullscreen requested on 0x%lx (EWMH)\n",
            (unsigned long)w);
    while (g_run) {
        sleep(1);
        XWindowAttributes root_attr = {};
        if (XGetWindowAttributes(d, root, &root_attr) &&
            (root_attr.width != sw || root_attr.height != sh)) {
            sw = root_attr.width;
            sh = root_attr.height;
            XMoveResizeWindow(d, w, 0, 0, sw, sh);
            send_state_msg(fs);
            XFlush(d);
        }
    }
    XCloseDisplay(d);
    return nullptr;
}

// ─── Power monitor (INA3221 over hwmon sysfs) ──────────────────────────────
// On Xavier NX the 3-rail INA3221 lives at /sys/class/hwmon/hwmonN/{in,curr}*.
// Each input file holds an int (mV / mA). Total board power = Σ V×I across the
// 3 rails. The files are 0400 root-only by default — set up a udev rule or the
// systemd one-shot (see deploy step) so the user can read them.
static int s_ina_idx = -1;

static int find_ina3221_hwmon() {
    for (int i = 0; i < 32; i++) {
        char p[128];
        snprintf(p, sizeof(p), "/sys/class/hwmon/hwmon%d/name", i);
        FILE* f = fopen(p, "r");
        if (!f) continue;
        char nm[64] = {0};
        if (fgets(nm, sizeof(nm), f)) {
            if (strstr(nm, "ina3221")) { fclose(f); return i; }
        }
        fclose(f);
    }
    return -1;
}

static float read_ina_power_mw() {
    if (s_ina_idx < 0) return 0.0f;
    float total = 0.0f;
    for (int r = 1; r <= 3; r++) {
        char pv[128], pc[128];
        snprintf(pv, sizeof(pv), "/sys/class/hwmon/hwmon%d/in%d_input",   s_ina_idx, r);
        snprintf(pc, sizeof(pc), "/sys/class/hwmon/hwmon%d/curr%d_input", s_ina_idx, r);
        FILE* fv = fopen(pv, "r");
        FILE* fc = fopen(pc, "r");
        if (!fv || !fc) { if (fv) fclose(fv); if (fc) fclose(fc); return 0.0f; }
        int mv = 0, ma = 0;
        if (fscanf(fv, "%d", &mv) != 1) mv = 0;
        if (fscanf(fc, "%d", &ma) != 1) ma = 0;
        fclose(fv); fclose(fc);
        total += (float)mv * (float)ma / 1000.0f;  // (mV × mA) / 1000 = mW
    }
    return total;
}

// ─── Tegrastats parser thread ──────────────────────────────────────────────
// Reads `tegrastats --interval 500` (lines are timestamp-prefixed, so we use
// strstr rather than sscanf-from-start) and parses CPU/RAM/GPU/temps.
// Total board power comes from the INA3221 sysfs (this tegrastats build does
// not emit VDD_IN on Xavier NX).
static void* tegrastats_thread(void*) {
    s_ina_idx = find_ina3221_hwmon();
    if (s_ina_idx < 0) fprintf(stderr, "ina3221: hwmon not found\n");
    FILE* p = popen("tegrastats --interval 500 2>/dev/null", "r");
    if (!p) { fprintf(stderr, "tegrastats: popen failed\n"); return nullptr; }
    char line[2048];
    while (g_run && fgets(line, sizeof(line), p)) {
        const char* ramp = strstr(line, "RAM ");
        if (ramp) {
            float ru, rt;
            if (sscanf(ramp, "RAM %f/%fMB", &ru, &rt) == 2) {
                s_ram_used_mb  = ru;
                s_ram_total_mb = rt;
            }
        }
        const char* cpu = strstr(line, "CPU [");
        if (cpu) {
            float sum = 0; int n = 0;
            const char* q = cpu + 5;
            while (n < 12 && *q && *q != ']') {
                int pct = 0;
                if (sscanf(q, "%d%%", &pct) == 1) { sum += pct; n++; }
                while (*q && *q != ',' && *q != ']') q++;
                if (*q == ',') q++;
            }
            if (n > 0) s_cpu_pct = sum / (float)n;
        }
        const char* gr = strstr(line, "GR3D_FREQ ");
        if (gr) { int g = 0; sscanf(gr + 10, "%d%%", &g); s_gpu_pct = (float)g; }
        const char* gt = strstr(line, "GPU@");
        if (gt) { float t = 0; sscanf(gt + 4, "%fC", &t); s_temp_gpu_c = t; }
        const char* ct = strstr(line, "CPU@");
        if (ct) { float t = 0; sscanf(ct + 4, "%fC", &t); s_temp_cpu_c = t; }
        s_power_mw = read_ina_power_mw();
    }
    pclose(p);
    return nullptr;
}

// ─── Keyboard control thread ────────────────────────────────────────────────
// Hotkeys (with auto-clamp):
//   1 / F1   DARK_GAMMA   ±  (P1 darken curve steepness)
//   2 / F2   DARK_GAIN    ±  (P1 overall multiplier)
//   3 / F3   CHROMA_BOOST ±  (P3 Cr/Cb scale-from-128 boost)
//   4 / F4   HIST_BLEND   ±  (how much hist-match leans on orig)
//   5 / F5   Y_OFFSET     ±  (additive Y bias on tone LUT)
//   ESC      quit
static void* keyboard_thread(void*) {
    Display* d = XOpenDisplay(nullptr);
    if (!d) { fprintf(stderr, "keyboard: cannot open display\n"); return nullptr; }
    Window root = DefaultRootWindow(d);
    auto grab = [&](KeySym k) {
        XGrabKey(d, XKeysymToKeycode(d, k), AnyModifier, root,
                 False, GrabModeAsync, GrabModeAsync);
    };
    grab(XK_1); grab(XK_F1);
    grab(XK_2); grab(XK_F2);
    grab(XK_3); grab(XK_F3);
    grab(XK_4); grab(XK_F4);
    grab(XK_5); grab(XK_F5);
    grab(XK_a); grab(XK_d);
    grab(XK_Escape);
    XSelectInput(d, root, KeyPressMask);
    printf("Keyboard: 1/F1 dark-gamma, 2/F2 dark-gain, 3/F3 chroma-boost, 4/F4 hist-blend, 5/F5 y-offset, A camera, D demo, ESC quit\n");
    auto clampf = [](float v, float lo, float hi){ return std::max(lo, std::min(v, hi)); };
    while (g_run) {
        while (XPending(d)) {
            XEvent ev; XNextEvent(d, &ev);
            if (ev.type != KeyPress) continue;
            KeySym k = XLookupKeysym(&ev.xkey, 0);
            switch (k) {
                // Identity (no darkening) at gamma=1.0, gain=1.0.
                // Range widened so user can fully brighten (gamma<1, gain>1) or
                // crush deep (gamma up to 8, gain near 0).
                case XK_1:  g_dark_gamma = clampf(g_dark_gamma + 0.10f, 0.30f, 8.0f); g_dark_lut_dirty = true; break;
                case XK_F1: g_dark_gamma = clampf(g_dark_gamma - 0.10f, 0.30f, 8.0f); g_dark_lut_dirty = true; break;
                case XK_2:
                    if (g_active_demo) g_demo_dark_gain = clampf(g_demo_dark_gain + 0.03f, 0.01f, 3.0f);
                    else g_camera_dark_gain = clampf(g_camera_dark_gain + 0.03f, 0.01f, 3.0f);
                    g_dark_lut_dirty = true;
                    break;
                case XK_F2:
                    if (g_active_demo) g_demo_dark_gain = clampf(g_demo_dark_gain - 0.03f, 0.01f, 3.0f);
                    else g_camera_dark_gain = clampf(g_camera_dark_gain - 0.03f, 0.01f, 3.0f);
                    g_dark_lut_dirty = true;
                    break;
                case XK_3:  g_chroma_boost = clampf(g_chroma_boost + 0.10f, 0.0f, 5.0f); break;
                case XK_F3: g_chroma_boost = clampf(g_chroma_boost - 0.10f, 0.0f, 5.0f); break;
                case XK_4:  g_hist_blend = clampf(g_hist_blend + 0.05f, 0.0f, 1.0f); break;
                case XK_F4: g_hist_blend = clampf(g_hist_blend - 0.05f, 0.0f, 1.0f); break;
                case XK_5:  g_y_offset = clampf(g_y_offset + 0.01f, -0.50f, 0.50f); break;
                case XK_F5: g_y_offset = clampf(g_y_offset - 0.01f, -0.50f, 0.50f); break;
                case XK_a:  g_input_request = 0; break;
                case XK_d:  g_input_request = 1; break;
                case XK_Escape: g_run = false; break;
            }
            fprintf(stderr, "TUNE  γ=%.2f gain=%.2f chroma=%.2f blend=%.2f y_off=%+.2f input_req=%d\n",
                    g_dark_gamma, current_dark_gain(), g_chroma_boost, g_hist_blend,
                    g_y_offset, g_input_request);
        }
        usleep(40000);
    }
    XCloseDisplay(d);
    return nullptr;
}

// Helper: regenerate dark LUT in host then upload to device
static void rebuild_dark_lut(unsigned char* host256, unsigned char* d_lut, cudaStream_t s)
{
    float gamma = g_dark_gamma, gain = current_dark_gain();
    for (int i = 0; i < 256; i++) {
        float v = powf(i / 255.0f, gamma) * gain * 255.0f;
        host256[i] = (unsigned char)std::min(std::max((int)(v + 0.5f), 0), 255);
    }
    cudaMemcpyAsync(d_lut, host256, 256, cudaMemcpyHostToDevice, s);
}

// ─── Camera pipeline (hardware MJPG decode → NVMM RGBA at 2K) ──────────────
// When file_input is non-null, decode that file (hardware H.264) instead of
// reading the live camera — used to feed a pre-recorded clip through the
// pipeline when no camera is attached.
struct CameraSource {
    std::string path;
    unsigned width, height, fps_num, fps_den;
};

// QUERYCAP must use per-node device_caps: metadata nodes share the device's
// aggregate capabilities with its capture node. Discovery never starts a stream.
static std::vector<CameraSource> find_cameras() {
    std::vector<CameraSource> result;
    glob_t nodes{};
    if (glob("/dev/video*", 0, nullptr, &nodes) != 0) { globfree(&nodes); return result; }
    for (size_t n = 0; n < nodes.gl_pathc; ++n) {
        int fd = open(nodes.gl_pathv[n], O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) { fprintf(stderr, "Camera skip %s: open failed\n", nodes.gl_pathv[n]); continue; }
        v4l2_capability cap{};
        if (ioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) { close(fd); continue; }
        unsigned caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
        if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
            fprintf(stderr, "Camera skip %s: non-capture/metadata caps=0x%08x\n", nodes.gl_pathv[n], caps);
            close(fd); continue;
        }
        bool mjpg = false;
        for (unsigned i = 0; ; ++i) {
            v4l2_fmtdesc fmt{}; fmt.index = i; fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (ioctl(fd, VIDIOC_ENUM_FMT, &fmt) < 0) break;
            if (fmt.pixelformat == V4L2_PIX_FMT_MJPEG) mjpg = true;
        }
        if (!mjpg) { fprintf(stderr, "Camera skip %s: no MJPG format\n", nodes.gl_pathv[n]); close(fd); continue; }
        std::vector<std::pair<unsigned, unsigned>> sizes;
        for (unsigned i = 0; ; ++i) {
            v4l2_frmsizeenum size{}; size.index = i; size.pixel_format = V4L2_PIX_FMT_MJPEG;
            if (ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &size) < 0) break;
            if (size.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
                if (size.discrete.width <= CAP_W && size.discrete.height <= CAP_H)
                    sizes.emplace_back(size.discrete.width, size.discrete.height);
            } else {
                // TRY_FMT is read-only and validates a bounded stepwise candidate.
                auto step = size.stepwise;
                unsigned w = std::min<unsigned>(CAP_W, step.max_width);
                unsigned h = std::min<unsigned>(CAP_H, step.max_height);
                if (w >= step.min_width && h >= step.min_height) {
                    w = step.min_width + (w - step.min_width) / std::max(1u, step.step_width) * std::max(1u, step.step_width);
                    h = step.min_height + (h - step.min_height) / std::max(1u, step.step_height) * std::max(1u, step.step_height);
                    v4l2_format fmt{}; fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                    fmt.fmt.pix.width = w; fmt.fmt.pix.height = h; fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
                    if (ioctl(fd, VIDIOC_TRY_FMT, &fmt) == 0 && fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_MJPEG &&
                        fmt.fmt.pix.width <= CAP_W && fmt.fmt.pix.height <= CAP_H)
                        sizes.emplace_back(fmt.fmt.pix.width, fmt.fmt.pix.height);
                }
                break;
            }
        }
        std::sort(sizes.begin(), sizes.end(), [](auto a, auto b) { return uint64_t(a.first)*a.second > uint64_t(b.first)*b.second; });
        for (auto size : sizes) {
            unsigned best_num = 0, best_den = 1;
            for (unsigned i = 0; ; ++i) {
                v4l2_frmivalenum interval{}; interval.index = i; interval.pixel_format = V4L2_PIX_FMT_MJPEG;
                interval.width = size.first; interval.height = size.second;
                if (ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &interval) < 0) break;
                v4l2_fract value{};
                if (interval.type == V4L2_FRMIVAL_TYPE_DISCRETE) value = interval.discrete;
                else {
                    value = interval.stepwise.max;
                    auto range = interval.stepwise;
                    if (range.min.numerator && range.min.denominator && range.max.numerator && range.max.denominator) {
                        if (uint64_t(range.min.denominator) <= uint64_t(FPS)*range.min.numerator)
                            value = range.min;
                        else if (uint64_t(range.max.denominator) <= uint64_t(FPS)*range.max.numerator) {
                            if (interval.type == V4L2_FRMIVAL_TYPE_CONTINUOUS) value = {1, FPS};
                            else if (range.step.numerator && range.step.denominator) {
                                // Exact rational ceil((1/FPS - min)/step).
                                using Wide = __int128;
                                Wide a = (Wide(range.min.denominator) - Wide(FPS)*range.min.numerator)*range.step.denominator;
                                Wide b = Wide(FPS)*range.min.denominator*range.step.numerator;
                                Wide count = (a+b-1)/b;
                                Wide num = Wide(range.min.numerator)*range.step.denominator + count*range.step.numerator*range.min.denominator;
                                Wide den = Wide(range.min.denominator)*range.step.denominator;
                                if (num <= std::numeric_limits<uint64_t>::max() && den <= std::numeric_limits<uint64_t>::max()) {
                                    uint64_t nn = uint64_t(num), dd = uint64_t(den), common = std::gcd(nn, dd);
                                    nn /= common; dd /= common;
                                    if (nn <= UINT32_MAX && dd <= UINT32_MAX && Wide(nn)*range.max.denominator <= Wide(range.max.numerator)*dd)
                                        value = {unsigned(nn), unsigned(dd)};
                                }
                            }
                        }
                    }
                }
                if (value.numerator && value.denominator && uint64_t(value.denominator) <= uint64_t(FPS)*value.numerator &&
                    uint64_t(value.denominator)*best_den > uint64_t(best_num)*value.numerator) {
                    best_num = value.denominator; best_den = value.numerator;
                }
                if (interval.type != V4L2_FRMIVAL_TYPE_DISCRETE) break;
            }
            if (best_num) {
                result.push_back({nodes.gl_pathv[n], size.first, size.second, best_num, best_den});
                fprintf(stderr, "Camera candidate %s: MJPG %ux%u %u/%u fps caps=0x%08x\n", nodes.gl_pathv[n], size.first, size.second, best_num, best_den, caps);
                break;
            }
        }
        close(fd);
    }
    globfree(&nodes);
    return result;
}

static std::string build_camera_pipeline(const char* file_input, const CameraSource* camera = nullptr) {
    std::ostringstream ss;
    if (file_input) {
        // sync=true preserves the recorded clip's timestamps during display;
        // drop=false + small max-buffers blocks (backpressure) instead
        // of discarding frames once our consumer falls behind — needed since
        // the recording path (CPU readback + software encode) is far slower
        // than hardware decode, and we want every source frame, not whichever
        // survives the queue.
        ss << "filesrc location=" << file_input << " ! qtdemux ! h264parse ! "
           << "nvv4l2decoder ! "
           << "nvvidconv ! video/x-raw(memory:NVMM),format=RGBA,width=" << IN_W
           << ",height=" << IN_H
           << " ! appsink name=sink emit-signals=false enable-last-sample=false sync=true max-buffers=4 drop=false";
    } else {
        ss << "v4l2src device=" << camera->path << " io-mode=2 ! "
           << "image/jpeg,width=" << camera->width << ",height=" << camera->height
           << ",framerate=" << camera->fps_num << "/" << camera->fps_den << " ! "
           << "nvv4l2decoder mjpeg=1 ! "
           << "nvvidconv ! video/x-raw(memory:NVMM),format=RGBA,width=" << IN_W
           << ",height=" << IN_H
           << " ! appsink name=sink emit-signals=false enable-last-sample=false sync=false max-buffers=2 drop=true";
    }
    return ss.str();
}

static void close_capture(GstElement*& cp, GstElement*& sk) {
    if (cp) gst_element_send_event(cp, gst_event_new_flush_start());
    if (sk) gst_element_set_state(sk, GST_STATE_NULL);
    if (cp) gst_element_set_state(cp, GST_STATE_NULL);
    if (sk) gst_object_unref(sk);
    if (cp) gst_object_unref(cp);
    cp = nullptr; sk = nullptr;
}

// A first decoded frame proves more than format enumeration. Each compatible
// node gets one bounded attempt; a busy/broken first node cannot starve others.
static bool open_capture(const char* file, GstElement*& cp, GstElement*& sk, GstSample*& first) {
    auto cameras = file ? std::vector<CameraSource>{{}} : find_cameras();
    for (const auto& camera : cameras) {
        auto pipeline = build_camera_pipeline(file, file ? nullptr : &camera);
        GError* error = nullptr;
        cp = gst_parse_launch(pipeline.c_str(), &error);
        if (error) { fprintf(stderr, "Capture parse: %s\n", error->message); g_error_free(error); }
        sk = cp ? gst_bin_get_by_name(GST_BIN(cp), "sink") : nullptr;
        if (sk && gst_element_set_state(cp, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE)
            first = gst_app_sink_try_pull_sample(GST_APP_SINK(sk), 3 * GST_SECOND);
        if (first) { fprintf(stderr, "Capture pipeline: %s\n", pipeline.c_str()); return true; }
        fprintf(stderr, "Capture unavailable: %s; trying next candidate\n", file ? file : camera.path.c_str());
        close_capture(cp, sk);
    }
    return false;
}

// Usage: nightvs_v2 [input_file] [record_file] [fps]
//   input_file  - decode this file instead of an automatically discovered camera
//   record_file - encode the composited canvas to this mp4 instead of nv3dsink
//   fps         - PTS spacing for record_file (default 45 if input_file given, else 30)
int main(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "--find-camera")) {
        auto cameras = find_cameras();
        if (cameras.empty()) return 1;
        puts(cameras.front().path.c_str());
        return 0;
    }
    const char* input_file  = (argc > 1 && argv[1][0] != '\0') ? argv[1] : nullptr;
    const char* record_file = (argc > 2 && argv[2][0] != '\0') ? argv[2] : nullptr;
    int out_fps = input_file ? 45 : FPS;
    if (argc > 3 && !parse_output_fps(argv[3], out_fps)) {
        fprintf(stderr, "Invalid fps: expected an integer from 1 to 1000000000\n");
        return 1;
    }
    g_active_demo = (input_file != nullptr);
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    // GStreamer + keyboard + tegrastats threads each touch Xlib; without
    // XInitThreads() the X server connection can deadlock or crash.
    XInitThreads();
    gst_init(nullptr, nullptr);

    cuInit(0);
    EGLDisplay egl_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(egl_dpy, nullptr, nullptr);

    // ── Build dark LUT on device ──
    unsigned char host_dark_lut[256];
    unsigned char* d_dark_lut = nullptr;
    cudaMalloc(&d_dark_lut, 256);
    cudaStream_t stream_setup; cudaStreamCreate(&stream_setup);
    rebuild_dark_lut(host_dark_lut, d_dark_lut, stream_setup);
    cudaStreamSynchronize(stream_setup);
    cudaStreamDestroy(stream_setup);
    g_dark_lut_dirty = false;

    // ── Capture pipeline ──
    GError* err = nullptr;
    GstElement* cp = nullptr;
    GstElement* sk = nullptr;
    GstSample* first_sample = nullptr;
    if (!open_capture(input_file, cp, sk, first_sample)) { fprintf(stderr, "No working compatible capture source\n"); return 1; }

    cudaSetDevice(0);
    cudaStream_t strm; cudaStreamCreate(&strm);

    // ── Load TRT engine ──
    TLog tlog;
    const char* engine_file = std::getenv("NIGHTVS_ENGINE");
    if (!engine_file || !engine_file[0]) engine_file = ENGINE;
    std::ifstream ef(engine_file, std::ios::binary | std::ios::ate);
    if (!ef) { fprintf(stderr, "Cannot open %s\n", engine_file); return 1; }
    size_t esz = (size_t)ef.tellg(); ef.seekg(0);
    std::vector<char> ed(esz); ef.read(ed.data(), esz);
    auto* rt   = nvinfer1::createInferRuntime(tlog);
    auto* eng  = rt->deserializeCudaEngine(ed.data(), esz);
    if (!eng) { fprintf(stderr, "TensorRT engine incompatible or corrupt\n"); return 1; }
    auto* tctx = eng->createExecutionContext();
    if (!tctx) { fprintf(stderr, "Cannot create TensorRT execution context\n"); return 1; }
    if (eng->getNbBindings() != 2 || !eng->bindingIsInput(0) || eng->bindingIsInput(1) ||
        eng->getBindingDataType(0) != nvinfer1::DataType::kFLOAT ||
        eng->getBindingDataType(1) != nvinfer1::DataType::kFLOAT ||
        !tctx->setBindingDimensions(0, nvinfer1::Dims4(1, 3, WORK_H, WORK_W))) {
        fprintf(stderr, "TensorRT binding contract mismatch (need FP32 RGB 1x3x180x320)\n");
        return 1;
    }
    for (int binding = 0; binding < 2; ++binding) {
        auto shape = tctx->getBindingDimensions(binding);
        if (shape.nbDims != 4 || shape.d[0] != 1 || shape.d[1] != 3 ||
            shape.d[2] != WORK_H || shape.d[3] != WORK_W) {
            fprintf(stderr, "TensorRT output/input shape mismatch\n"); return 1;
        }
    }
    printf("TRT engine loaded: %s\n", engine_file);

    // ── TRT buffers ──
    size_t tsz = (size_t)3 * WORK_H * WORK_W * sizeof(float);
    void *d_ti = nullptr, *d_to = nullptr;
    cudaMalloc(&d_ti, tsz);
    cudaMalloc(&d_to, tsz);
    void* bd[2] = { d_ti, d_to };

    // ── Histogram device buffers ──
    // Algorithm-side (Y channel only): orig, dark, enh
    unsigned int *d_hist_orig = nullptr, *d_hist_dark = nullptr, *d_hist_enh = nullptr;
    cudaMalloc((void**)&d_hist_orig, 256 * sizeof(unsigned int));
    cudaMalloc((void**)&d_hist_dark, 256 * sizeof(unsigned int));
    cudaMalloc((void**)&d_hist_enh,  256 * sizeof(unsigned int));
    // Display-side (RGB 3-channel): orig × {B,G,R} and p3 × {B,G,R}
    unsigned int *d_hist_orig_b = nullptr, *d_hist_orig_g = nullptr, *d_hist_orig_r = nullptr;
    unsigned int *d_hist_p3_b   = nullptr, *d_hist_p3_g   = nullptr, *d_hist_p3_r   = nullptr;
    for (auto pp : { &d_hist_orig_b, &d_hist_orig_g, &d_hist_orig_r,
                     &d_hist_p3_b,   &d_hist_p3_g,   &d_hist_p3_r }) {
        cudaMalloc((void**)pp, 256 * sizeof(unsigned int));
    }
    unsigned int h_hist_orig_rgb[3][256];
    unsigned int h_hist_p3_rgb  [3][256];

    // ── Tone LUT device buffer ──
    unsigned char* d_tone_lut = nullptr;
    cudaMalloc((void**)&d_tone_lut, 256);
    // (d_hist_pred removed — RGB hists are sampled directly from P3 now)

    // ── Output NVMM canvases (circular buffers of 2560×1600 RGBA) ──
    constexpr int NBUF = 3;
    NvBufSurface* out_surf[NBUF] = {};
    unsigned char* out_ptr[NBUF] = {};
    int out_pitch[NBUF] = {};
    CUgraphicsResource out_res[NBUF] = {};
    {
        NvBufSurfaceCreateParams op = {};
        op.gpuId = 0; op.width = OUT_W; op.height = OUT_H;
        op.colorFormat = NVBUF_COLOR_FORMAT_RGBA;
        op.layout = NVBUF_LAYOUT_PITCH;
        op.memType = NVBUF_MEM_DEFAULT;
        for (int i = 0; i < NBUF; i++) {
            if (NvBufSurfaceCreate(&out_surf[i], 1, &op) != 0) { fprintf(stderr, "out create failed\n"); return 1; }
            if (NvBufSurfaceMapEglImage(out_surf[i], 0) != 0)    { fprintf(stderr, "EGL map failed\n"); return 1; }
            EGLImageKHR eimg = (EGLImageKHR)out_surf[i]->surfaceList[0].mappedAddr.eglImage;
            CUeglFrame frame = {};
            if (cuGraphicsEGLRegisterImage(&out_res[i], eimg, CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE) != CUDA_SUCCESS) return 1;
            if (cuGraphicsResourceGetMappedEglFrame(&frame, out_res[i], 0, 0) != CUDA_SUCCESS) return 1;
            out_ptr[i]   = (unsigned char*)frame.frame.pPitch[0];
            out_pitch[i] = (int)frame.pitch;
        }
        // Clear all canvases once
        for (int i = 0; i < NBUF; i++) {
            cudaMemset2DAsync(out_ptr[i], out_pitch[i], 0, OUT_W * 4, OUT_H, strm);
        }
        cudaStreamSynchronize(strm);
    }
    printf("Output NVMM canvases created (%dx%d RGBA × %d)\n", OUT_W, OUT_H, NBUF);

    // ── Query screen dims ──
    int x_screen_w = OUT_W, x_screen_h = OUT_H;
    {
        Display* xq = XOpenDisplay(nullptr);
        if (xq) {
            int sn = DefaultScreen(xq);
            x_screen_w = DisplayWidth(xq, sn);
            x_screen_h = DisplayHeight(xq, sn);
            XCloseDisplay(xq);
        }
        fprintf(stderr, "screen %dx%d\n", x_screen_w, x_screen_h);
    }

    // ── Display / record pipeline ──
    // record_file set: canvas is read back to host (cudaMemcpy2D), converted
    // RGBA→I420 with OpenCV, and software-encoded — used when no monitor is
    // attached. (nvvidconv's NvBufSurfTransform rejects the appsrc-wrapped
    // NvBufSurface hack used for nv3dsink zero-copy, so HW encode via
    // nvv4l2h264enc isn't reachable from this appsrc without a real NVMM
    // GstAllocator buffer; CPU path avoids that entirely.)
    char ps[768];
    if (record_file) {
        snprintf(ps, sizeof(ps),
            "appsrc name=src emit-signals=false is-live=true format=3 "
            "caps=video/x-raw,format=I420,width=%d,height=%d,framerate=%d/1 "
            "! videoconvert ! x264enc speed-preset=ultrafast tune=zerolatency bitrate=16000 key-int-max=%d "
            "! h264parse ! qtmux ! filesink location=%s",
            OUT_W, OUT_H, out_fps, out_fps, record_file);
    } else {
        snprintf(ps, sizeof(ps),
            "appsrc name=src emit-signals=false is-live=true format=3 "
            "caps=video/x-raw(memory:NVMM),format=RGBA,width=%d,height=%d,framerate=%d/1 "
            "! nv3dsink name=disp sync=false",
            OUT_W, OUT_H, out_fps);
    }
    GstElement* dp = gst_parse_launch(ps, &err);
    if (!dp) { fprintf(stderr, "display parse failed: %s\n", err ? err->message : "?"); return 1; }
    GstElement* sr = gst_bin_get_by_name(GST_BIN(dp), "src");
    GstElement* disp = gst_bin_get_by_name(GST_BIN(dp), "disp");
    if (disp) {
        g_object_set(disp,
                     "window-x", 0,
                     "window-y", 0,
                     "window-width",  x_screen_w,
                     "window-height", x_screen_h,
                     NULL);
        gst_object_unref(disp);
    }
    gst_element_set_state(dp, GST_STATE_PLAYING);

    // Spawn keyboard, telemetry, and EWMH fullscreen threads.  The fullscreen
    // helper uses the window manager's native fullscreen state only; it never
    // unmaps or changes override_redirect, which would detach nv3dsink from
    // Mutter on this JetPack release.
    pthread_t kb_tid, ts_tid, fs_tid;
    pthread_create(&kb_tid, nullptr, keyboard_thread, nullptr);
    pthread_create(&ts_tid, nullptr, tegrastats_thread, nullptr);
    pthread_detach(ts_tid);
    if (!record_file) {
        pthread_create(&fs_tid, nullptr, force_fullscreen_thread, nullptr);
    }

    // ── NVMM input EGL cache ──
    std::unordered_map<int, EglMapping> egl_cache;
    auto map_nvmm = [&](GstSample* sam, int* pitch) -> const unsigned char* {
        GstBuffer* buf = gst_sample_get_buffer(sam);
        GstMapInfo mi;
        if (!gst_buffer_map(buf, &mi, GST_MAP_READ)) return nullptr;
        NvBufSurface* surf = (NvBufSurface*)mi.data;
        int fd = (int)surf->surfaceList[0].bufferDesc;
        if (egl_cache.find(fd) == egl_cache.end()) {
            if (NvBufSurfaceMapEglImage(surf, 0) != 0) { gst_buffer_unmap(buf, &mi); return nullptr; }
            EGLImageKHR eimg = (EGLImageKHR)surf->surfaceList[0].mappedAddr.eglImage;
            EglMapping m = {};
            cuGraphicsEGLRegisterImage(&m.resource, eimg, CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY);
            cuGraphicsResourceGetMappedEglFrame(&m.eglFrame, m.resource, 0, 0);
            egl_cache[fd] = m;
        }
        gst_buffer_unmap(buf, &mi);
        const EglMapping& m = egl_cache[fd];
        *pitch = (int)m.eglFrame.pitch;
        return (const unsigned char*)m.eglFrame.frame.pPitch[0];
    };

    // ── Host histogram + LUT buffers ──
    unsigned int h_hist_orig[256], h_hist_dark[256], h_hist_enh[256];
    unsigned char h_tone_lut[256];
    for (int i = 0; i < 256; i++) h_tone_lut[i] = (unsigned char)i;  // identity init

    // ── Info canvas (left-bottom panel) ──
    // Layout: 1280×880 BGRA, painted on CPU via cv::putText, uploaded to NVMM region (0, 720)..(1280, 1600)
    constexpr int INFO_W = 1280, INFO_H = 880;
    cv::Mat info_canvas(INFO_H, INFO_W, CV_8UC4, cv::Scalar(20, 20, 20, 255));

    // ── Main loop ──
    int frame_idx = 0, ri = 0;
    auto t0 = std::chrono::steady_clock::now();
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms  = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    double t_pull = 0, t_kern = 0, t_sync = 0, t_push = 0;
    // EMA timings (more responsive than cumulative averages for live monitoring)
    double ema_pull = 0, ema_kern = 0, ema_sync = 0, ema_push = 0, ema_fps = 0;
    constexpr int FPS_HIST_N = 180;     // ring buffer length for FPS sparkline
    double fps_hist[FPS_HIST_N] = {0};
    int fps_head = 0;
    GstSample* prev_sam = nullptr;
    bool active_demo = g_active_demo;

    auto switch_capture = [&](bool use_demo) -> bool {
        if (!use_demo && find_cameras().empty()) {
            fprintf(stderr, "No compatible camera; preserving current input\n");
            return true;
        }
        // The Jetson decoder has limited hardware instances.  Fully release
        // the old decoder before starting the next source, otherwise a
        // demo-to-camera switch can wait indefinitely for decoder resources.
        cudaStreamSynchronize(strm);
        if (first_sample) { gst_sample_unref(first_sample); first_sample = nullptr; }
        if (prev_sam) { gst_sample_unref(prev_sam); prev_sam = nullptr; }
        for (auto& kv : egl_cache) cuGraphicsUnregisterResource(kv.second.resource);
        egl_cache.clear();
        gst_element_send_event(cp, gst_event_new_flush_start());
        gst_element_set_state(sk, GST_STATE_NULL);
        gst_element_set_state(cp, GST_STATE_NULL);
        gst_object_unref(sk);
        gst_object_unref(cp);
        cp = nullptr;
        sk = nullptr;

        const char* next_input = use_demo ? DEMO_FILE : nullptr;
        if (!open_capture(next_input, cp, sk, first_sample)) {
            // Failed camera attempts must not turn a working demo into a null
            // source. Restore it after fully releasing the failed decoder.
            if (!use_demo && active_demo && open_capture(DEMO_FILE, cp, sk, first_sample)) {
                fprintf(stderr, "Camera unavailable; restored DEMO LOOP\n");
                return true;
            }
            g_run = false; return false;
        }
        active_demo = use_demo;
        g_active_demo = use_demo;
        g_dark_lut_dirty = true;
        fprintf(stderr, "INPUT switched to %s\n", use_demo ? "DEMO LOOP" : "CAMERA");
        return true;
    };

    int exit_code = 0;
    auto last_capture = now();
    while (g_run) {
        int request = g_input_request;
        if (request >= 0) {
            g_input_request = -1;
            bool want_demo = (request == 1);
            if (want_demo != active_demo) {
                if (!switch_capture(want_demo)) { exit_code = 1; break; }
                last_capture = now();
            }
        }

        auto tp0 = now();
        GstSample* sam = first_sample ? first_sample : gst_app_sink_try_pull_sample(GST_APP_SINK(sk), GST_SECOND / 10);
        first_sample = nullptr;
        if (!sam) {
            GstBus* capture_bus = gst_element_get_bus(cp);
            GstMessage* failure = gst_bus_pop_filtered(capture_bus, GST_MESSAGE_ERROR);
            gst_object_unref(capture_bus);
            if (failure) {
                GError* capture_error = nullptr; gchar* debug = nullptr;
                gst_message_parse_error(failure, &capture_error, &debug);
                fprintf(stderr, "capture error: %s\n", capture_error->message);
                g_error_free(capture_error); g_free(debug); gst_message_unref(failure);
                exit_code = 1;
                break;
            }
            // Rewind the built-in demonstration clip at EOS.  A transient
            // camera timeout is non-fatal and simply retries on the next loop.
            if (active_demo && gst_app_sink_is_eos(GST_APP_SINK(sk))) {
                gst_element_seek_simple(cp, GST_FORMAT_TIME,
                    (GstSeekFlags)(GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT), 0);
            }
            if (!active_demo &&
                std::chrono::duration<double>(now() - last_capture).count() > 15.0) {
                fprintf(stderr, "camera stalled for 15s; requesting supervised recovery\n");
                exit_code = 1;
                break;
            }
            continue;
        }
        last_capture = now();
        int sp = 0;
        const unsigned char* src = map_nvmm(sam, &sp);
        if (!src) { gst_sample_unref(sam); continue; }
        auto tp1 = now();

        // Where to write P1 and P3 within the output NVMM canvas
        unsigned char* canvas = out_ptr[ri];
        int cpitch = out_pitch[ri];
        unsigned char* p1_slot = canvas + 0 /*y=0*/ * cpitch + 0 /*x=0*/ * 4;
        unsigned char* p3_slot = canvas + 0 /*y=0*/ * cpitch + PANEL_W * 4;

        // Refresh dark LUT if keyboard changed γ/gain
        if (g_dark_lut_dirty) {
            rebuild_dark_lut(host_dark_lut, d_dark_lut, strm);
            g_dark_lut_dirty = false;
        }

        // 1. Zero histograms (algorithm + display sets)
        cudaMemsetAsync(d_hist_orig,   0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_dark,   0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_enh,    0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_orig_b, 0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_orig_g, 0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_orig_r, 0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_p3_b,   0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_p3_g,   0, 256 * sizeof(unsigned int), strm);
        cudaMemsetAsync(d_hist_p3_r,   0, 256 * sizeof(unsigned int), strm);

        // 2. preprocess kernel: input → P1 NVMM slot + TRT input + 5 histograms
        launch_preprocess(
            src, sp, p1_slot, cpitch, (float*)d_ti,
            d_hist_orig, d_hist_dark,
            d_hist_orig_b, d_hist_orig_g, d_hist_orig_r,
            d_dark_lut,
            IN_W, IN_H, PANEL_W, PANEL_H, WORK_W, WORK_H, strm);

        // 3. TRT inference
        tctx->enqueueV2(bd, strm, nullptr);

        // 4. extract enhanced Y histogram
        launch_extract_enh_y((float*)d_to, d_hist_enh, WORK_W, WORK_H, strm);

        // 5. sync to get histograms back, compute LUT on CPU, upload
        cudaMemcpyAsync(h_hist_orig, d_hist_orig, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_dark, d_hist_dark, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_enh,  d_hist_enh,  256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaStreamSynchronize(strm);
        auto tp2 = now();

        build_tone_lut_y(h_hist_dark, h_hist_enh, h_hist_orig, h_tone_lut);
        cudaMemcpyAsync(d_tone_lut, h_tone_lut, 256, cudaMemcpyHostToDevice, strm);

        // (Predicted Y histogram path removed — we now sample actual P3 RGB hists.)

        // 6. apply LUT to P1 slot, write to P3 slot
        launch_apply_lut_panel(p1_slot, cpitch, p3_slot, cpitch, d_tone_lut,
                               PANEL_W, PANEL_H, g_chroma_boost, strm);

        // 6b. compute P3 RGB histograms (sampled at WORK res from the just-written P3 panel)
        launch_compute_p3_rgb_hist(p3_slot, cpitch,
                                    d_hist_p3_b, d_hist_p3_g, d_hist_p3_r,
                                    PANEL_W, PANEL_H, WORK_W, WORK_H, strm);

        // 6c. download RGB hists for max-count normalization
        cudaMemcpyAsync(h_hist_orig_rgb[0], d_hist_orig_b, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_orig_rgb[1], d_hist_orig_g, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_orig_rgb[2], d_hist_orig_r, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_p3_rgb[0],   d_hist_p3_b,   256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_p3_rgb[1],   d_hist_p3_g,   256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaMemcpyAsync(h_hist_p3_rgb[2],   d_hist_p3_r,   256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, strm);
        cudaStreamSynchronize(strm);
        // KDE-smoothed max (same σ=1.5 bin gaussian the kernel uses).
        // Smoothing reduces spiky peaks, so raw max would visually compress the curve.
        auto kde_max = [](const unsigned int* h) -> float {
            const float TWOSIG2 = 2.0f * 1.5f * 1.5f;
            float mx = 0;
            for (int i = 0; i < 256; i++) {
                int lo = std::max(0, i - 4), hi = std::min(255, i + 4);
                float vsum = 0, wsum = 0;
                for (int b = lo; b <= hi; b++) {
                    float d = (float)(b - i);
                    float w = expf(-d * d / TWOSIG2);
                    vsum += w * (float)h[b];
                    wsum += w;
                }
                float v = wsum > 0 ? vsum / wsum : 0;
                if (v > mx) mx = v;
            }
            return mx;
        };
        float max_orig_rgb = 1.0f, max_p3_rgb = 1.0f;
        for (int c = 0; c < 3; c++) {
            float m1 = kde_max(h_hist_orig_rgb[c]); if (m1 > max_orig_rgb) max_orig_rgb = m1;
            float m2 = kde_max(h_hist_p3_rgb[c]);   if (m2 > max_p3_rgb)   max_p3_rgb   = m2;
        }

        // 6d. Layout: bottom-right stacked
        //   ORIG hist top    : (PANEL_W .. DISP_W, PANEL_H .. PANEL_H + HIST_H_HALF)
        //   FINAL hist bottom: (PANEL_W .. DISP_W, PANEL_H + HIST_H_HALF .. OUT_H)
        constexpr int HIST_Y0     = PANEL_H;
        constexpr int HIST_TOTAL  = OUT_H - PANEL_H;       // 880
        constexpr int HIST_H_HALF = HIST_TOTAL / 2;        // 440
        constexpr int HIST_W_     = PANEL_W;               // 1280 (right half)
        const int HIST_X0 = PANEL_W;                       // start at col 1280
        launch_render_hist_rgb(d_hist_orig_b, d_hist_orig_g, d_hist_orig_r,
                                max_orig_rgb, canvas, cpitch,
                                HIST_X0, HIST_Y0,
                                HIST_W_, HIST_H_HALF, strm);
        launch_render_hist_rgb(d_hist_p3_b, d_hist_p3_g, d_hist_p3_r,
                                max_p3_rgb, canvas, cpitch,
                                HIST_X0, HIST_Y0 + HIST_H_HALF,
                                HIST_W_, HIST_H_HALF, strm);
        // 6e. Left-bottom info panel — two columns:
        //   left column  : title + pipeline params + hotkeys
        //   right column : EMA-smoothed timing bars + FPS sparkline
        info_canvas.setTo(cv::Scalar(18, 18, 18, 255));

        auto putT = [&](cv::Point p, const char* s, double scale, int thick, cv::Scalar col) {
            cv::putText(info_canvas, s, p, cv::FONT_HERSHEY_SIMPLEX,
                        scale, col, thick, cv::LINE_AA);
        };

        char buf[160];

        // ── Left column (x = 30..620) ─────────────────────────────────────────
        // Stack title + FPS on two lines so the wide title stays inside the column.
        int xl = 30;
        putT(cv::Point(xl, 50),  "nightvs_v2  C++/CUDA", 0.9,  2, cv::Scalar(220, 220, 220, 255));
        double fps_ui_scale = active_demo ? 1.0 : CAMERA_FPS_UI_SCALE;
        snprintf(buf, sizeof(buf), "%.1f FPS", ema_fps * fps_ui_scale);
        putT(cv::Point(xl, 110), buf, 1.6, 3, cv::Scalar(96, 255, 96, 255));

        putT(cv::Point(xl, 175), "Pipeline params:", 0.85, 2, cv::Scalar(220, 220, 220, 255));
        snprintf(buf, sizeof(buf), "  DARK_GAMMA    %.2f", g_dark_gamma);  putT(cv::Point(xl, 210), buf, 0.7, 1, cv::Scalar(220,220,220,255));
        snprintf(buf, sizeof(buf), "  DARK_GAIN     %.2f", current_dark_gain()); putT(cv::Point(xl, 240), buf, 0.7, 1, cv::Scalar(220,220,220,255));
        snprintf(buf, sizeof(buf), "  CHROMA_BOOST  %.2f", g_chroma_boost);putT(cv::Point(xl, 270), buf, 0.7, 1, cv::Scalar(220,220,220,255));
        snprintf(buf, sizeof(buf), "  HIST_BLEND    %.2f", g_hist_blend);  putT(cv::Point(xl, 300), buf, 0.7, 1, cv::Scalar(220,220,220,255));
        snprintf(buf, sizeof(buf), "  Y_OFFSET      %+.2f", g_y_offset);   putT(cv::Point(xl, 330), buf, 0.7, 1, cv::Scalar(220,220,220,255));
        snprintf(buf, sizeof(buf), "  INPUT         %s", active_demo ? "DEMO LOOP" : "CAMERA");
        putT(cv::Point(xl, 360), buf, 0.7, 1, cv::Scalar(220,220,220,255));

        putT(cv::Point(xl, 398), "Hotkeys (focus this monitor):", 0.75, 2, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 430), "  1/F1  dark gamma  +/-", 0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 458), "  2/F2  dark gain   +/-", 0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 486), "  3/F3  chroma      +/-", 0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 514), "  4/F4  hist blend  +/-", 0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 542), "  5/F5  Y offset    +/-", 0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 570), "  A     camera input",     0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 598), "  D     demo video loop",  0.65, 1, cv::Scalar(200,200,140,255));
        putT(cv::Point(xl, 626), "  ESC   quit",             0.65, 1, cv::Scalar(200,200,140,255));

        static const std::string footer_text = decode_footer_text();
        putT(cv::Point(xl, INFO_H - 28), footer_text.c_str(), 0.58, 1,
             cv::Scalar(170, 170, 170, 255));

        // Vertical separator between columns
        cv::line(info_canvas, cv::Point(636, 40), cv::Point(636, INFO_H - 40),
                 cv::Scalar(60, 60, 60, 255), 1, cv::LINE_AA);

        // ── Right column (x = 660..1250) — performance monitor ────────────────
        int xr = 660;
        putT(cv::Point(xr, 50), "Frame timings (EMA, ms):", 0.85, 2, cv::Scalar(220, 220, 220, 255));

        const int BAR_X       = xr;
        const int LABEL_W     = 180;
        const int BAR_TOTAL_W = 580;                   // ends at x=1240
        const int BAR_TRACK_W = BAR_TOTAL_W - LABEL_W;
        const double FULL_MS  = 50.0;
        const double BUDGET   = 1000.0 / out_fps;      // ms budget @ out_fps

        auto draw_timing = [&](const char* label, double v, cv::Scalar col, int y) {
            char b[80];
            snprintf(b, sizeof(b), "%-10s %5.1f", label, v);
            putT(cv::Point(BAR_X, y), b, 0.7, 1, cv::Scalar(220, 220, 220, 255));
            int by = y + 8;
            const int bh = 14;
            cv::rectangle(info_canvas, cv::Rect(BAR_X + LABEL_W, by, BAR_TRACK_W, bh),
                          cv::Scalar(45, 45, 45, 255), cv::FILLED);
            int budget_x = BAR_X + LABEL_W + (int)(BAR_TRACK_W * BUDGET / FULL_MS);
            cv::line(info_canvas, cv::Point(budget_x, by - 4),
                     cv::Point(budget_x, by + bh + 4),
                     cv::Scalar(96, 220, 96, 255), 1);
            double frac = std::min(v / FULL_MS, 1.0);
            int fw = (int)(BAR_TRACK_W * frac);
            cv::rectangle(info_canvas, cv::Rect(BAR_X + LABEL_W, by, fw, bh), col, cv::FILLED);
        };
        int bar_y0 = 85;
        const int BAR_ROW_H = 44;
        draw_timing("pull",      ema_pull, cv::Scalar(160, 96,  255, 255), bar_y0 + 0 * BAR_ROW_H);
        draw_timing("kern+sync", ema_kern, cv::Scalar(64,  180, 255, 255), bar_y0 + 1 * BAR_ROW_H);
        draw_timing("lut+kern",  ema_sync, cv::Scalar(64,  220, 200, 255), bar_y0 + 2 * BAR_ROW_H);
        draw_timing("push",      ema_push, cv::Scalar(96,  255, 96,  255), bar_y0 + 3 * BAR_ROW_H);

        // TOTAL frame time
        double total_ms = ema_pull + ema_kern + ema_sync + ema_push;
        snprintf(buf, sizeof(buf), "TOTAL  %5.1f / %4.1f ms (budget @%d fps)",
                 total_ms, BUDGET, out_fps);
        cv::Scalar tot_col = total_ms <= BUDGET ? cv::Scalar(96, 255, 96, 255)
                                                 : cv::Scalar(96, 96, 255, 255);
        int total_y = bar_y0 + 4 * BAR_ROW_H + 6;
        putT(cv::Point(BAR_X, total_y), buf, 0.7, 2, tot_col);

        // ── System monitor (Jetson live — populated by tegrastats thread) ───
        int sys_y0 = total_y + 32;
        putT(cv::Point(xr, sys_y0), "System monitor (Jetson live):",
             0.8, 2, cv::Scalar(220, 220, 220, 255));

        auto draw_sys_bar = [&](const char* text, float frac, cv::Scalar col, int y) {
            putT(cv::Point(BAR_X, y), text, 0.7, 1, cv::Scalar(220, 220, 220, 255));
            int by = y + 8;
            const int bh = 14;
            cv::rectangle(info_canvas, cv::Rect(BAR_X + LABEL_W, by, BAR_TRACK_W, bh),
                          cv::Scalar(45, 45, 45, 255), cv::FILLED);
            int fw = (int)(BAR_TRACK_W * std::min(std::max(frac, 0.0f), 1.0f));
            cv::rectangle(info_canvas, cv::Rect(BAR_X + LABEL_W, by, fw, bh), col, cv::FILLED);
        };

        int sb_y = sys_y0 + 34;
        char sb_text[80];
        snprintf(sb_text, sizeof(sb_text), "CPU       %5.1f%%", s_cpu_pct);
        draw_sys_bar(sb_text, s_cpu_pct / 100.0f,
                     cv::Scalar(255, 180, 80, 255), sb_y); sb_y += 40;

        float ram_frac = s_ram_total_mb > 0 ? s_ram_used_mb / s_ram_total_mb : 0.0f;
        snprintf(sb_text, sizeof(sb_text), "RAM    %4.0f/%4.0fMB", s_ram_used_mb, s_ram_total_mb);
        draw_sys_bar(sb_text, ram_frac,
                     cv::Scalar(180, 120, 255, 255), sb_y); sb_y += 40;

        snprintf(sb_text, sizeof(sb_text), "GPU       %5.1f%%", s_gpu_pct);
        draw_sys_bar(sb_text, s_gpu_pct / 100.0f,
                     cv::Scalar(96, 220, 200, 255), sb_y); sb_y += 40;

        if (s_power_mw > 1.0f) {
            snprintf(sb_text, sizeof(sb_text),
                     "PWR  %5.2f W   T(CPU) %4.1fC   T(GPU) %4.1fC",
                     s_power_mw / 1000.0f, s_temp_cpu_c, s_temp_gpu_c);
        } else {
            snprintf(sb_text, sizeof(sb_text),
                     "PWR   n/a       T(CPU) %4.1fC   T(GPU) %4.1fC",
                     s_temp_cpu_c, s_temp_gpu_c);
        }
        cv::Scalar pwr_col = (s_temp_gpu_c >= 75.0f || s_temp_cpu_c >= 75.0f)
                             ? cv::Scalar(96, 96, 255, 255)
                             : cv::Scalar(255, 220, 120, 255);
        putT(cv::Point(BAR_X, sb_y), sb_text, 0.7, 1, pwr_col);
        sb_y += 30;

        // FPS sparkline (bottom of right column)
        int sp_label_y = sb_y + 8;
        putT(cv::Point(xr, sp_label_y), "FPS history (last 6 s):",
             0.75, 2, cv::Scalar(220, 220, 220, 255));
        cv::Rect spr(xr, sp_label_y + 14, BAR_TOTAL_W, 140);
        cv::rectangle(info_canvas, spr, cv::Scalar(28, 28, 28, 255), cv::FILLED);
        cv::rectangle(info_canvas, spr, cv::Scalar(60, 60, 60, 255), 1);
        const double FPS_MAX_AXIS = 52.5;
        int y45 = spr.y + spr.height - (int)(45.0 * spr.height / FPS_MAX_AXIS);
        int y225 = spr.y + spr.height - (int)(22.5 * spr.height / FPS_MAX_AXIS);
        cv::line(info_canvas, cv::Point(spr.x, y45), cv::Point(spr.x + spr.width, y45),
                 cv::Scalar(70, 110, 70, 255), 1, cv::LINE_AA);
        cv::line(info_canvas, cv::Point(spr.x, y225), cv::Point(spr.x + spr.width, y225),
                 cv::Scalar(60, 60, 60, 255), 1, cv::LINE_AA);
        for (int i = 1; i < FPS_HIST_N; i++) {
            int idx0 = (fps_head + i - 1) % FPS_HIST_N;
            int idx1 = (fps_head + i)     % FPS_HIST_N;
            double v0 = std::min(fps_hist[idx0] * fps_ui_scale, FPS_MAX_AXIS);
            double v1 = std::min(fps_hist[idx1] * fps_ui_scale, FPS_MAX_AXIS);
            if (v0 <= 0.5 && v1 <= 0.5) continue;
            cv::Point p0(spr.x + (i - 1) * spr.width / FPS_HIST_N,
                         spr.y + spr.height - (int)(v0 * spr.height / FPS_MAX_AXIS));
            cv::Point p1(spr.x + i * spr.width / FPS_HIST_N,
                         spr.y + spr.height - (int)(v1 * spr.height / FPS_MAX_AXIS));
            cv::line(info_canvas, p0, p1, cv::Scalar(96, 255, 96, 255), 2, cv::LINE_AA);
        }
        putT(cv::Point(spr.x + spr.width - 80, y45 - 4), "45 fps", 0.5, 1, cv::Scalar(120, 180, 120, 255));
        putT(cv::Point(spr.x + spr.width - 80, y225 - 4), "22.5 fps", 0.5, 1, cv::Scalar(110, 110, 110, 255));

        // Convert BGRA → RGBA (swap R and B channels) for NVMM
        cv::Mat rgba_view;
        cv::cvtColor(info_canvas, rgba_view, cv::COLOR_BGRA2RGBA);
        // Upload to NVMM canvas at (0, 720)
        cudaMemcpy2DAsync(
            canvas + PANEL_H * cpitch + 0, cpitch,
            rgba_view.data, INFO_W * 4,
            INFO_W * 4, INFO_H, cudaMemcpyHostToDevice, strm);

        auto tp3 = now();

        // 7. push canvas — zero-copy NVMM to nv3dsink, or CPU readback + I420
        // to the software recorder (see pipeline construction comment above).
        GstBuffer* ob = nullptr;
        if (record_file) {
            static cv::Mat rgba_host(OUT_H, OUT_W, CV_8UC4);
            cudaMemcpy2D(rgba_host.data, (size_t)OUT_W * 4, canvas, (size_t)cpitch,
                         (size_t)OUT_W * 4, OUT_H, cudaMemcpyDeviceToHost);
            static cv::Mat i420;
            cv::cvtColor(rgba_host, i420, cv::COLOR_RGBA2YUV_I420);
            gsize sz = i420.total() * i420.elemSize();
            ob = gst_buffer_new_allocate(nullptr, sz, nullptr);
            GstMapInfo mi2;
            gst_buffer_map(ob, &mi2, GST_MAP_WRITE);
            memcpy(mi2.data, i420.data, sz);
            gst_buffer_unmap(ob, &mi2);
        } else {
            ob = gst_buffer_new_wrapped_full(
                GST_MEMORY_FLAG_READONLY, (gpointer)out_surf[ri], sizeof(NvBufSurface),
                0, sizeof(NvBufSurface), nullptr, nullptr);
        }
        // Recording uses wall-clock PTS so a two-hour capture remains two
        // hours long even if software encoding processes slightly below the
        // nominal frame rate. Live display keeps deterministic frame spacing.
        GST_BUFFER_PTS(ob) = record_file
            ? (guint64)std::chrono::duration_cast<std::chrono::nanoseconds>(
                  now() - t0).count()
            : (guint64)frame_idx * (GST_SECOND / out_fps);
        GST_BUFFER_DURATION(ob) = GST_SECOND / out_fps;
        gst_app_src_push_buffer(GST_APP_SRC(sr), ob);
        auto tp4 = now();

        if (prev_sam) gst_sample_unref(prev_sam);
        prev_sam = sam;
        ri = (ri + 1) % NBUF;

        double dt_pull = ms(tp0, tp1);
        double dt_kern = ms(tp1, tp2);
        double dt_sync = ms(tp2, tp3);
        double dt_push = ms(tp3, tp4);
        t_pull += dt_pull; t_kern += dt_kern; t_sync += dt_sync; t_push += dt_push;
        // EMA (α = 0.08 → ~half-life of 8 frames @ 23 fps ≈ 0.35 s)
        const double alpha = 0.08;
        ema_pull = (frame_idx == 0) ? dt_pull : ((1.0 - alpha) * ema_pull + alpha * dt_pull);
        ema_kern = (frame_idx == 0) ? dt_kern : ((1.0 - alpha) * ema_kern + alpha * dt_kern);
        ema_sync = (frame_idx == 0) ? dt_sync : ((1.0 - alpha) * ema_sync + alpha * dt_sync);
        ema_push = (frame_idx == 0) ? dt_push : ((1.0 - alpha) * ema_push + alpha * dt_push);
        double frame_ms = dt_pull + dt_kern + dt_sync + dt_push;
        double inst_fps = frame_ms > 0.1 ? 1000.0 / frame_ms : 0.0;
        ema_fps  = (frame_idx == 0) ? inst_fps : ((1.0 - alpha) * ema_fps + alpha * inst_fps);
        fps_hist[fps_head] = inst_fps;
        fps_head = (fps_head + 1) % FPS_HIST_N;
        frame_idx++;
        if (frame_idx % 60 == 0) {
            double el = std::chrono::duration<double>(now() - t0).count();
            printf("\r%4d frames  %5.1f fps  pull %.1f kern+sync %.1f lut+kern %.1f push %.1f (ms)",
                   frame_idx, frame_idx / el,
                   t_pull / frame_idx, t_kern / frame_idx, t_sync / frame_idx, t_push / frame_idx);
            fflush(stdout);
        }
    }

    g_run = false;
    pthread_join(kb_tid, nullptr);
    if (!record_file) pthread_join(fs_tid, nullptr);
    cudaStreamSynchronize(strm);
    double el = std::chrono::duration<double>(now() - t0).count();
    printf("\nDone: %d frames in %.1fs = %.1f fps\n", frame_idx, el, el > 0 ? frame_idx / el : 0.0);

    // If recording, push EOS through encoder+muxer and wait for it to drain
    // before tearing down — otherwise qtmux never writes its moov atom and
    // the mp4 is unplayable.
    if (record_file && sr) {
        fprintf(stderr, "flushing recording...\n");
        gst_app_src_end_of_stream(GST_APP_SRC(sr));
        GstBus* bus = gst_element_get_bus(dp);
        GstMessage* msg = gst_bus_timed_pop_filtered(
            bus, 15 * GST_SECOND,
            (GstMessageType)(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
        if (msg) {
            if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
                GError* gerr; gchar* dbg;
                gst_message_parse_error(msg, &gerr, &dbg);
                fprintf(stderr, "record pipeline error: %s\n", gerr->message);
                g_error_free(gerr); g_free(dbg);
            }
            gst_message_unref(msg);
        }
        gst_object_unref(bus);
        fprintf(stderr, "recording flushed: %s\n", record_file);
    }

    // ── Cleanup ──
    // Release sink-owned wrapped output buffers before destroying surfaces.
    // Otherwise nv3dsink/encoder can still reference them during shutdown.
    gst_element_set_state(dp, GST_STATE_NULL);
    if (first_sample) { gst_sample_unref(first_sample); first_sample = nullptr; }
    if (prev_sam) gst_sample_unref(prev_sam);
    for (auto& kv : egl_cache) cuGraphicsUnregisterResource(kv.second.resource);
    for (int i = 0; i < NBUF; i++) {
        cuGraphicsUnregisterResource(out_res[i]);
        NvBufSurfaceDestroy(out_surf[i]);
    }
    if (cp) {
        // Wake a converter blocked on its pool before NULL activation waits
        // for the streaming lock (JetPack 5 nvvidconv + bounded appsink).
        gst_element_send_event(cp, gst_event_new_flush_start());
        if (sk) gst_element_set_state(sk, GST_STATE_NULL);
        gst_element_set_state(cp, GST_STATE_NULL);
    }
    eglTerminate(egl_dpy);
    if (sk) gst_object_unref(sk);
    gst_object_unref(sr);
    gst_object_unref(dp);
    if (cp) gst_object_unref(cp);
    cudaFree(d_dark_lut); cudaFree(d_tone_lut);
    cudaFree(d_hist_orig); cudaFree(d_hist_dark); cudaFree(d_hist_enh);
    cudaFree(d_hist_orig_b); cudaFree(d_hist_orig_g); cudaFree(d_hist_orig_r);
    cudaFree(d_hist_p3_b);   cudaFree(d_hist_p3_g);   cudaFree(d_hist_p3_r);
    cudaFree(d_ti); cudaFree(d_to);
    cudaStreamDestroy(strm);
    tctx->destroy(); eng->destroy(); rt->destroy();
    return exit_code;
}
