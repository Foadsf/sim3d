"""Blind pure-CPU Computational Microscopy & Sensor-Fusion Engine (System Under Test).

Algorithms implemented:
  1. IMU exposure-window blur gating & gyro-prior sub-pixel alignment.
  2. Wronski-style Handheld Multi-Frame RAW Bayer Super-Resolution (joint demosaicing +
     structure-tensor-steered anisotropic kernel regression + local robustness gating).
  3. Total-Variation-regularized Richardson-Lucy PSF deconvolution.
  4. Breathing-compensated Focus Stacking (Laplacian pyramid AiF) + Shape-from-Focus (SFF)
     sub-plane micrometer 3D height mapping + ISO 25178 areal surface metrology (Sa, Sq, Sz).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

def bayer_rggb_to_quad_luma(raw: np.ndarray) -> np.ndarray:
    """Convert (H, W) RGGB Bayer frame into an alias-free (H/2, W/2) quad luminance guide."""
    r = raw[0::2, 0::2]
    g = 0.5 * (raw[0::2, 1::2] + raw[1::2, 0::2])
    b = raw[1::2, 1::2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def bilinear_demosaic_baseline(raw: np.ndarray) -> np.ndarray:
    """Single-frame bilinear demosaicing baseline (for A/B super-resolution benchmarking)."""
    h, w = raw.shape
    pad = np.pad(raw, 1, mode="reflect")
    r = np.zeros_like(raw)
    g = np.zeros_like(raw)
    b = np.zeros_like(raw)

    r[0::2, 0::2] = raw[0::2, 0::2]
    g[0::2, 1::2] = raw[0::2, 1::2]
    g[1::2, 0::2] = raw[1::2, 0::2]
    b[1::2, 1::2] = raw[1::2, 1::2]

    r[0::2, 1::2] = 0.5 * (pad[1:-1:2, 1:-1:2] + pad[1:-1:2, 3::2])
    r[1::2, 0::2] = 0.5 * (pad[1:-1:2, 1:-1:2] + pad[3::2, 1:-1:2])
    r[1::2, 1::2] = 0.25 * (pad[1:-1:2, 1:-1:2] + pad[1:-1:2, 3::2] + pad[3::2, 1:-1:2] + pad[3::2, 3::2])

    b[1::2, 0::2] = 0.5 * (pad[2::2, 0:-2:2] + pad[2::2, 2::2])
    b[0::2, 1::2] = 0.5 * (pad[0:-2:2, 2::2] + pad[2::2, 2::2])
    b[0::2, 0::2] = 0.25 * (pad[0:-2:2, 0:-2:2] + pad[0:-2:2, 2::2] + pad[2::2, 0:-2:2] + pad[2::2, 2::2])

    g[0::2, 0::2] = 0.25 * (pad[0:-2:2, 1:-1:2] + pad[2::2, 1:-1:2] + pad[1:-1:2, 0:-2:2] + pad[1:-1:2, 2::2])
    g[1::2, 1::2] = 0.25 * (pad[1:-1:2, 2::2] + pad[3::2, 2::2] + pad[2::2, 1:-1:2] + pad[2::2, 3::2])
    return np.stack([r, g, b], axis=-1)

def imu_gate_sharp_frames(
    frame_t_s: np.ndarray,
    exposure_s: float,
    imu_data: dict[str, np.ndarray],
    keep_fraction: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank burst frames by integrated gyroscope angular travel during exposure; select sharpest subset."""
    t_imu = imu_data["t_ns"].astype(np.float64) * 1e-9
    gyro = imu_data["gyro"]
    n = len(frame_t_s)
    motion_scores = np.zeros(n, dtype=np.float64)

    for k, t0 in enumerate(frame_t_s):
        mask = (t_imu >= t0) & (t_imu <= t0 + exposure_s)
        if np.any(mask):
            # Angular displacement proxy across exposure window (radians)
            motion_scores[k] = float(np.mean(np.linalg.norm(gyro[mask], axis=1)) * exposure_s)
        else:
            idx = int(np.clip(np.searchsorted(t_imu, t0), 0, len(t_imu) - 1))
            motion_scores[k] = float(np.linalg.norm(gyro[idx]) * exposure_s)

    n_keep = max(4, min(n, int(round(n * keep_fraction))))
    order = np.argsort(motion_scores)
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[order[:n_keep]] = True
    # Always preserve frame 0 as the reference gauge frame
    keep_mask[0] = True
    return keep_mask, motion_scores

def _lucas_kanade_subpixel_shift(
    ref_img: np.ndarray,
    mov_img: np.ndarray,
    init_dx: float = 0.0,
    init_dy: float = 0.0,
    n_iters: int = 18,
    border: int = 4,
) -> tuple[float, float]:
    """Estimate (dx, dy) such that ref_img(y + dy, x + dx) ~= mov_img(y, x) via Gauss-Newton LK."""
    h, w = ref_img.shape
    # Normalize mean/std per frame so AC flicker brightness jumps do not bias shift estimates
    r0 = (ref_img - np.mean(ref_img)) / max(float(np.std(ref_img)), 1e-6)
    m0 = (mov_img - np.mean(mov_img)) / max(float(np.std(mov_img)), 1e-6)

    # Smooth spatial gradients of reference image
    gy, gx = np.gradient(gaussian_filter(r0, sigma=0.7))
    yy, xx = np.meshgrid(np.arange(border, h - border, dtype=np.float64),
                         np.arange(border, w - border, dtype=np.float64), indexing="ij")
    m_roi = m0[border : h - border, border : w - border]

    dx, dy = float(init_dx), float(init_dy)
    for _ in range(n_iters):
        y_q = yy + dy
        x_q = xx + dx
        r_w = map_coordinates(r0, [y_q, x_q], order=1, mode="reflect")
        ix = map_coordinates(gx, [y_q, x_q], order=1, mode="reflect")
        iy = map_coordinates(gy, [y_q, x_q], order=1, mode="reflect")
        err = m_roi - r_w

        # Huber IRLS weight suppresses edge outliers & flicker banding
        w_rob = 1.0 / np.maximum(1.0, np.abs(err) / 1.5)
        h11 = float(np.sum(w_rob * ix * ix)) + 1e-6
        h12 = float(np.sum(w_rob * ix * iy))
        h22 = float(np.sum(w_rob * iy * iy)) + 1e-6
        b1 = float(np.sum(w_rob * ix * err))
        b2 = float(np.sum(w_rob * iy * err))

        det = h11 * h22 - h12 * h12
        if abs(det) < 1e-10:
            break
        ddx = (h22 * b1 - h12 * b2) / det
        ddy = (-h12 * b1 + h11 * b2) / det
        dx += float(np.clip(ddx, -1.5, 1.5))
        dy += float(np.clip(ddy, -1.5, 1.5))
        if ddx * ddx + ddy * ddy < 1e-8:
            break
    return dx, dy

def _phase_correlation_shift(ref_img: np.ndarray, mov_img: np.ndarray) -> tuple[float, float]:
    """Integer-pixel (dx, dy) with mov(y, x) ~= ref(y + dy, x + dx) from the normalised cross-power spectrum.

    Gives Gauss-Newton LK a start inside its ~1 px capture range for shifts of many pixels.
    """
    h, w = ref_img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    a = (ref_img - np.mean(ref_img)) / max(float(np.std(ref_img)), 1e-6) * win
    b = (mov_img - np.mean(mov_img)) / max(float(np.std(mov_img)), 1e-6) * win
    cross = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
    cross /= np.maximum(np.abs(cross), 1e-12)
    corr = np.real(np.fft.ifft2(cross))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w if ix > w // 2 else ix
    return float(-dx), float(-dy)  # the peak sits at the content displacement, i.e. minus d

def align_bayer_burst_subpixel(
    raw_burst: np.ndarray,
    frame_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Coarse-to-fine sub-pixel native translation estimation for every burst frame vs frame 0."""
    n = len(raw_burst)
    idxs = np.arange(n) if frame_indices is None else np.asarray(frame_indices, dtype=int)
    ref_quad = bayer_rggb_to_quad_luma(raw_burst[0])
    ref_g = bilinear_demosaic_baseline(raw_burst[0])[..., 1]

    shifts = np.zeros((n, 2), dtype=np.float64)
    for k in idxs:
        if k == 0:
            continue
        # Coarse alignment on alias-free 2x2 Bayer quad luminance (1 quad px = 2 native px)
        mov_quad = bayer_rggb_to_quad_luma(raw_burst[k])
        pc_dx, pc_dy = _phase_correlation_shift(ref_quad, mov_quad)
        dx_q, dy_q = _lucas_kanade_subpixel_shift(ref_quad, mov_quad, pc_dx, pc_dy, n_iters=14, border=3)
        # Fine sub-pixel refinement on native green channel
        mov_g = bilinear_demosaic_baseline(raw_burst[k])[..., 1]
        dx, dy = _lucas_kanade_subpixel_shift(ref_g, mov_g, 2.0 * dx_q, 2.0 * dy_q, n_iters=16, border=6)
        shifts[k] = [dx, dy]
    return shifts

def _compute_anisotropic_inv_cov(guide_hr: np.ndarray, sigma_min: float = 0.58, sigma_iso: float = 0.85) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-pixel inverse covariance [a, b, c] of the Wronski structure-tensor kernel on HR grid."""
    gy, gx = np.gradient(gaussian_filter(guide_hr, sigma=0.9))
    jxx = gaussian_filter(gx * gx, sigma=1.4)
    jyy = gaussian_filter(gy * gy, sigma=1.4)
    jxy = gaussian_filter(gx * gy, sigma=1.4)

    tr = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = np.maximum(0.5 * (tr - disc), 0.0)

    # Edge strength & coherence control elongation along edges vs isotropic denoising in flat zones
    coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-6)
    edge_conf = np.clip(lam1 / (np.percentile(lam1, 85) + 1e-6), 0.0, 1.0)

    # Eigenvector e1 (gradient / across-edge direction)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    c_th = np.cos(theta)
    s_th = np.sin(theta)

    # Narrow across edge (sigma1), stretched along edge (sigma2)
    sig1 = sigma_iso * (1.0 - edge_conf) + sigma_min * edge_conf
    sig2 = sigma_iso * (1.0 - edge_conf) + (sigma_min * (1.0 + 2.2 * coherence)) * edge_conf

    inv_s1 = 1.0 / np.maximum(sig1 * sig1, 0.15)
    inv_s2 = 1.0 / np.maximum(sig2 * sig2, 0.15)

    # Omega^{-1} = inv_s1 * e1 e1^T + inv_s2 * e2 e2^T = [[a, b], [b, c]]
    a = inv_s1 * (c_th * c_th) + inv_s2 * (s_th * s_th)
    b = (inv_s1 - inv_s2) * (c_th * s_th)
    c = inv_s1 * (s_th * s_th) + inv_s2 * (c_th * c_th)
    return a, b, c

def handheld_raw_mfsr_wronski(
    raw_burst: np.ndarray,
    shifts_px: np.ndarray,
    keep_mask: np.ndarray | None = None,
    scale: int = 2,
    robustness_sigma: float = 0.12,
) -> np.ndarray:
    """Joint Bayer demosaicing & multi-frame super-resolution via anisotropic kernel regression.

    Returns (H*scale, W*scale, 3) linear RGB image reconstructed directly from scattered RAW samples.
    """
    n_frames, h, w = raw_burst.shape
    hr_h, hr_w = h * scale, w * scale
    active = np.ones(n_frames, dtype=bool) if keep_mask is None else np.asarray(keep_mask, dtype=bool)

    # Build base guide on HR grid for structure-tensor steering and photometric robustness
    base_rgb = bilinear_demosaic_baseline(raw_burst[0])
    base_luma = 0.2126 * base_rgb[..., 0] + 0.7152 * base_rgb[..., 1] + 0.0722 * base_rgb[..., 2]
    guide_hr = zoom(base_luma, zoom=scale, order=1)
    base_hr = np.stack([zoom(base_rgb[..., ch], zoom=scale, order=1) for ch in range(3)], axis=-1)
    a_inv, b_inv, c_inv = _compute_anisotropic_inv_cov(guide_hr)

    # Precompute native pixel coordinates for the 4 RGGB Bayer sub-planes -> mapped to RGB channels (0, 1, 1, 2)
    bayer_planes = [
        (0, 0, 0),  # (row_off, col_off, rgb_channel): R
        (0, 1, 1),  # Gr
        (1, 0, 1),  # Gb
        (1, 1, 2),  # B
    ]

    num = np.zeros((hr_h, hr_w, 3), dtype=np.float64)
    den = np.zeros((hr_h, hr_w, 3), dtype=np.float64)
    radius = 2  # 5x5 HR splat footprint

    # Normalise every frame to the burst-mean level (not frame 0, whose AC-flicker phase is arbitrary:
    # anchoring to it imprints a +/-flicker-depth DC bias on the whole merged image)
    base_mean = float(np.mean([np.mean(raw_burst[k]) for k in range(n_frames) if active[k]])) + 1e-6

    for k in range(n_frames):
        if not active[k]:
            continue
        # Compensate frame-wide flicker brightness shift before merging
        gain_comp = base_mean / (float(np.mean(raw_burst[k])) + 1e-6)
        raw_k = np.clip(raw_burst[k] * gain_comp, 0.0, 1.5)
        dx_k, dy_k = float(shifts_px[k, 0]), float(shifts_px[k, 1])

        for r0, c0, ch in bayer_planes:
            vals = raw_k[r0::2, c0::2].ravel()
            yy_n, xx_n = np.meshgrid(
                np.arange(r0, h, 2, dtype=np.float64),
                np.arange(c0, w, 2, dtype=np.float64),
                indexing="ij",
            )
            # Exact pixel-center coordinate on HR grid: u_hr = scale * (u_nat + 0.5 + dx) - 0.5
            x_hr = scale * (xx_n.ravel() + 0.5 + dx_k) - 0.5
            y_hr = scale * (yy_n.ravel() + 0.5 + dy_k) - 0.5

            ix0 = np.rint(x_hr).astype(np.int32)
            iy0 = np.rint(y_hr).astype(np.int32)
            in_core = (ix0 >= 0) & (ix0 < hr_w) & (iy0 >= 0) & (iy0 < hr_h)
            if not np.any(in_core):
                continue

            x_hr = x_hr[in_core]
            y_hr = y_hr[in_core]
            ix0 = ix0[in_core]
            iy0 = iy0[in_core]
            vals = vals[in_core]

            # Local photometric robustness weight R_hat_k (base frame k==0 gets full trust = 1.0)
            if k == 0:
                r_hat = np.ones_like(vals)
            else:
                ref_v = base_hr[iy0, ix0, ch]
                diff = vals - ref_v
                r_hat = np.exp(-0.5 * (diff / robustness_sigma) ** 2)

            # Vectorized 5x5 anisotropic Gaussian kernel splatting onto HR grid
            for oy in range(-radius, radius + 1):
                ty = iy0 + oy
                vy = (ty >= 0) & (ty < hr_h)
                for ox in range(-radius, radius + 1):
                    tx = ix0 + ox
                    valid = vy & (tx >= 0) & (tx < hr_w)
                    if not np.any(valid):
                        continue
                    tx_v = tx[valid]
                    ty_v = ty[valid]
                    dx_s = tx_v.astype(np.float64) - x_hr[valid]
                    dy_s = ty_v.astype(np.float64) - y_hr[valid]
                    # Quadratic form d^T Omega^{-1} d at destination HR pixel
                    q = (
                        a_inv[ty_v, tx_v] * dx_s * dx_s
                        + 2.0 * b_inv[ty_v, tx_v] * dx_s * dy_s
                        + c_inv[ty_v, tx_v] * dy_s * dy_s
                    )
                    w_splat = np.exp(-0.5 * q) * r_hat[valid]
                    np.add.at(num[:, :, ch], (ty_v, tx_v), vals[valid] * w_splat)
                    np.add.at(den[:, :, ch], (ty_v, tx_v), w_splat)

    # Blend with base_hr only if any extreme border pixel received zero splat weight
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), base_hr)
    return np.clip(out, 0.0, 1.0)

def richardson_lucy_tv_deconvolve(
    rgb_img: np.ndarray,
    psf_sigma_px: float = 0.75,
    n_iters: int = 8,
    tv_lambda: float = 0.0025,
) -> np.ndarray:
    """Edge-preserving Total-Variation-damped Richardson-Lucy PSF deconvolution (pure NumPy/SciPy)."""
    if psf_sigma_px < 0.25 or n_iters <= 0:
        return rgb_img.copy()

    eps = 1e-6
    est = np.clip(rgb_img.astype(np.float64), eps, 1.0)
    obs = np.clip(rgb_img.astype(np.float64), eps, 1.0)

    for _ in range(n_iters):
        for ch in range(3):
            u = est[..., ch]
            conv = gaussian_filter(u, sigma=psf_sigma_px, mode="reflect")
            ratio = obs[..., ch] / np.maximum(conv, eps)
            corr = gaussian_filter(ratio, sigma=psf_sigma_px, mode="reflect")

            if tv_lambda > 0.0:
                gy, gx = np.gradient(u)
                gnorm = np.sqrt(gx * gx + gy * gy + 1e-8)
                div = np.gradient(gx / gnorm, axis=1) + np.gradient(gy / gnorm, axis=0)
                reg = np.clip(1.0 - tv_lambda * div, 0.75, 1.35)
                est[..., ch] = np.clip((u / reg) * corr, 0.0, 1.0)
            else:
                est[..., ch] = np.clip(u * corr, 0.0, 1.0)

    return est

def _laplacian_pyramid_fuse(images: np.ndarray, weights: np.ndarray, levels: int = 4) -> np.ndarray:
    """Multi-scale Laplacian pyramid blending for halo-free All-in-Focus (AiF) stacking."""
    n, h, w, c = images.shape
    w_sum = np.sum(weights, axis=0, keepdims=True)
    w_norm = weights / np.maximum(w_sum, 1e-8)

    # Build Gaussian pyramid of weights and Laplacian pyramid of RGB slices
    g_imgs = [images]
    g_wts = [w_norm]
    for _ in range(levels - 1):
        prev_i = g_imgs[-1]
        prev_w = g_wts[-1]
        nxt_i = np.stack(
            [np.stack([gaussian_filter(prev_i[k, ..., ch], sigma=1.6) for ch in range(c)], axis=-1) for k in range(n)],
            axis=0,
        )
        nxt_w = np.stack([gaussian_filter(prev_w[k], sigma=1.6) for k in range(n)], axis=0)
        g_imgs.append(nxt_i)
        g_wts.append(nxt_w)

    fused = np.sum(g_imgs[-1] * g_wts[-1][..., None], axis=0)
    for lvl in range(levels - 2, -1, -1):
        lap_i = g_imgs[lvl] - g_imgs[lvl + 1]
        fused = fused + np.sum(lap_i * g_wts[lvl][..., None], axis=0)
    return np.clip(fused, 0.0, 1.0)

def focus_stack_and_sff_topography(
    raw_zstack: np.ndarray,
    focus_z_um: np.ndarray,
    breathing_scales: np.ndarray,
    sml_step: int = 1,
    agg_sigma: float = 1.6,
) -> dict[str, object]:
    """Compensate VCM breathing + hand drift, fuse All-in-Focus RGB, and recover 3D SFF height map.

    Computes ISO 25178 areal surface roughness parameters (Sa, Sq, Sz) on the recovered height field.
    """
    n_slices, h, w = raw_zstack.shape
    cx, cy = 0.5 * w, 0.5 * h
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)

    # 1. Demosaic each slice, invert VCM focus breathing scale, and register residual XY hand tremor
    aligned_rgb = np.empty((n_slices, h, w, 3), dtype=np.float64)
    aligned_gray = np.empty((n_slices, h, w), dtype=np.float64)

    ref_rgb = bilinear_demosaic_baseline(raw_zstack[0])
    ref_gray = 0.2126 * ref_rgb[..., 0] + 0.7152 * ref_rgb[..., 1] + 0.0722 * ref_rgb[..., 2]
    aligned_rgb[0] = ref_rgb
    aligned_gray[0] = ref_gray

    for k in range(1, n_slices):
        rgb_k = bilinear_demosaic_baseline(raw_zstack[k])
        sc = float(breathing_scales[k])
        # Undo VCM breathing scale prior to XY registration
        u_sc = cx + (uu - cx) * sc - 0.5
        v_sc = cy + (vv - cy) * sc - 0.5
        debreathed = np.stack(
            [map_coordinates(rgb_k[..., ch], [v_sc, u_sc], order=1, mode="reflect") for ch in range(3)],
            axis=-1,
        )
        gray_k = 0.2126 * debreathed[..., 0] + 0.7152 * debreathed[..., 1] + 0.0722 * debreathed[..., 2]
        # Align sequentially against adjacent slice (overlapping DoF keeps registration locked)
        dx, dy = _lucas_kanade_subpixel_shift(aligned_gray[k - 1], gray_k, 0.0, 0.0, n_iters=14, border=5)
        u_al = (uu - 0.5) - dx
        v_al = (vv - 0.5) - dy
        aligned_rgb[k] = np.stack(
            [map_coordinates(debreathed[..., ch], [v_al, u_al], order=1, mode="reflect") for ch in range(3)],
            axis=-1,
        )
        aligned_gray[k] = 0.2126 * aligned_rgb[k, ..., 0] + 0.7152 * aligned_rgb[k, ..., 1] + 0.0722 * aligned_rgb[k, ..., 2]

    # 2. Sum-Modified-Laplacian (SML) Focus Volume F(k, y, x)
    f_vol = np.empty((n_slices, h, w), dtype=np.float64)
    st = max(1, int(sml_step))
    for k in range(n_slices):
        g = aligned_gray[k]
        p = np.pad(g, st, mode="reflect")
        dxx = np.abs(2.0 * g - p[st:-st, : -2 * st] - p[st:-st, 2 * st :])
        dyy = np.abs(2.0 * g - p[: -2 * st, st:-st] - p[2 * st :, st:-st])
        f_vol[k] = gaussian_filter(dxx + dyy, sigma=agg_sigma)

    # 3. Sub-plane 3-point log-Gaussian peak fitting for continuous height map z_hat(y, x)
    k_best = np.argmax(f_vol, axis=0)
    z_map = focus_z_um[k_best].astype(np.float64)
    dz = float(focus_z_um[1] - focus_z_um[0]) if n_slices > 1 else 0.0

    yy_i, xx_i = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    interior = (k_best > 0) & (k_best < n_slices - 1)
    if np.any(interior) and abs(dz) > 1e-9:
        kb = k_best[interior]
        yi = yy_i[interior]
        xi = xx_i[interior]
        fm = np.log(np.maximum(f_vol[kb - 1, yi, xi], 1e-12))
        f0 = np.log(np.maximum(f_vol[kb, yi, xi], 1e-12))
        fp = np.log(np.maximum(f_vol[kb + 1, yi, xi], 1e-12))
        denom = 2.0 * (fm - 2.0 * f0 + fp)
        delta = np.where(denom < -1e-9, np.clip((fm - fp) / np.where(denom < -1e-9, denom, -1.0), -0.5, 0.5), 0.0)
        z_map[interior] = focus_z_um[kb] + delta * dz

    # Light median/Gaussian denoising on height map
    z_map = gaussian_filter(z_map, sigma=0.8)

    # 4. Halo-free All-in-Focus composite via sharpened softmax weights + Laplacian pyramid
    f_norm = f_vol / np.maximum(np.max(f_vol, axis=0, keepdims=True), 1e-12)
    wts = np.power(np.clip(f_norm, 0.0, 1.0), 4.0)
    aif_rgb = _laplacian_pyramid_fuse(aligned_rgb, wts, levels=4)

    # 5. ISO 25178 areal surface roughness (Sa, Sq, Sz) after least-squares plane leveling
    roi = z_map[4:-4, 4:-4]
    ry, rx = np.meshgrid(np.arange(roi.shape[0], dtype=np.float64), np.arange(roi.shape[1], dtype=np.float64), indexing="ij")
    A = np.column_stack([rx.ravel(), ry.ravel(), np.ones(roi.size)])
    plane_coeff, _, _, _ = np.linalg.lstsq(A, roi.ravel(), rcond=None)
    z_leveled = roi - (A @ plane_coeff).reshape(roi.shape)

    sa_um = float(np.mean(np.abs(z_leveled)))
    sq_um = float(np.sqrt(np.mean(z_leveled ** 2)))
    sz_um = float(np.max(z_leveled) - np.min(z_leveled))

    return {
        "aif_rgb": aif_rgb,
        "height_map_um": z_map,
        "focus_volume": f_vol,
        "iso25178": {"Sa_um": sa_um, "Sq_um": sq_um, "Sz_um": sz_um},
    }
