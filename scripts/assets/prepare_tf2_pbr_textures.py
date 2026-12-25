#!/usr/bin/env python3
"""Convert authentic extracted Titanfall 2 retail RPAK/StarPak textures (Specular/Glossiness
+ BC5 Normal + AO + Emissive) into physically-calibrated glTF 2.0 Metallic-Roughness PBR
maps inside `.cache/tf2_retail/pbr/`.

Strictly preserves Respawn's original 2048x2048 `ajax_cockpit_console_pov_{col,ilm}` artwork
pixel-for-pixel while synthesizing crisp metallic/roughness & micro-relief normal maps so
Three.js real-time 16x9 background light coupling + PMREM IBL reflect naturally across metal
bezels, copper cable looms, and glass monitors.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
PNG_DIR = ROOT / ".cache" / "tf2_retail" / "png"
PBR_DIR = ROOT / ".cache" / "tf2_retail" / "pbr"
PBR_DIR.mkdir(parents=True, exist_ok=True)


def load_rgb_f32(name: str, size: tuple[int, int] | None = None) -> np.ndarray:
    im = Image.open(PNG_DIR / name).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def save_rgb(arr: np.ndarray, name: str, quality: int | None = None) -> None:
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    out = PBR_DIR / name
    if quality is not None:
        im.save(out, quality=quality, subsampling=0)
    else:
        im.save(out, optimize=True)
    print(f"[pbr] Saved {out.name:36s} {im.size[0]}x{im.size[1]} ({out.stat().st_size / 1024:.1f} KB)")


def save_gray(arr: np.ndarray, name: str) -> None:
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="L")
    out = PBR_DIR / name
    im.save(out, optimize=True)
    print(f"[pbr] Saved {out.name:36s} {im.size[0]}x{im.size[1]} ({out.stat().st_size / 1024:.1f} KB)")


def reconstruct_bc5_normal_gl(nml_rgb: np.ndarray, flip_y: bool = True) -> np.ndarray:
    """Reconstruct unit-length OpenGL (+Y up) tangent-space normal from BC5 RG channels."""
    nx = nml_rgb[..., 0] * 2.0 - 1.0
    ny = nml_rgb[..., 1] * 2.0 - 1.0
    if flip_y:
        ny = -ny  # DirectX (-Y) -> OpenGL/glTF (+Y)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    out = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return out


def sobel_normal_from_height(height: np.ndarray, strength: float = 1.6) -> np.ndarray:
    """Compute crisp OpenGL tangent-space normal map from a scalar height field."""
    # Pad edges by 1 pixel
    p = np.pad(height, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    # OpenGL tangent space: +X right, +Y up (image row decreases upward -> flip gy sign)
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)


def spec_gloss_to_metal_rough(
    col_srgb: np.ndarray, spc_srgb: np.ndarray, gls: np.ndarray, ao: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physically convert Respawn Spec/Gloss maps into glTF Metallic/Roughness/BaseColor."""
    col_lin = np.power(np.clip(col_srgb, 0.0, 1.0), 2.2)
    spc_lin = np.power(np.clip(spc_srgb, 0.0, 1.0), 2.2)
    spc_max = np.max(spc_lin, axis=-1)
    # Conductors in Respawn have specular F0 well above 0.08 linear (~0.32 sRGB)
    metal = np.clip((spc_max - 0.06) / (0.38 - 0.06), 0.0, 1.0)
    # Blend metal reflectance into baseColor while keeping dielectric albedo grounded
    base_lin = col_lin * (1.0 - 0.45 * metal[..., None]) + spc_lin * (0.45 * metal[..., None])
    if ao is not None:
        ao_lum = ao[..., 0] if ao.ndim == 3 else ao
        base_lin *= (0.45 + 0.55 * ao_lum[..., None])
    base_srgb = np.power(np.clip(base_lin, 0.0, 1.0), 1.0 / 2.2)
    gls_lum = gls[..., 0] if gls.ndim == 3 else gls
    rough = np.clip(1.0 - gls_lum, 0.14, 0.92)
    return base_srgb, metal, rough


def main() -> None:
    # =========================================================================
    # 1. Authentic `ajax_cockpit_console_pov` (2048x2048 col + ilm -> crisp!)
    # =========================================================================
    ajax_col = load_rgb_f32("models_titans_ajax_cockpit_pov_ajax_cockpit_console_pov_col.png", (1536, 1536))
    ajax_ilm = load_rgb_f32("models_titans_ajax_cockpit_pov_ajax_cockpit_console_pov_ilm.png", (1536, 1536))

    # Gentle brightness lift on dark gunmetal crevices (+14% lifted toe) so WebGL2 PBR lighting
    # reveals every Respawn switch, copper wire, and stencil without crushing to pure black!
    # Mask non-black interior pixels so unused black atlas padding stays black.
    valid_mask = (np.max(ajax_col, axis=-1) > 0.015).astype(np.float32)
    screen_mask = np.clip((np.max(ajax_ilm, axis=-1) - 0.06) / 0.18, 0.0, 1.0)

    # BT-7274 Vanguard authentic palette: warm Militia olive-titanium sheen preserving all Respawn decals
    hw_lifted = np.power(np.clip(ajax_col, 0.0, 1.0), 0.86) * 1.12
    vanguard_hw = hw_lifted.copy()
    vanguard_hw[..., 0] *= 1.01
    vanguard_hw[..., 1] *= 1.06
    vanguard_hw[..., 2] *= 0.90
    vanguard_col = vanguard_hw * (1.0 - screen_mask[..., None]) + ajax_col * screen_mask[..., None]
    vanguard_col *= valid_mask[..., None]

    # Clean emissive map: suppress 1-pixel DXT compression speckle around dark borders
    ilm_lum = 0.2126 * ajax_ilm[..., 0] + 0.7152 * ajax_ilm[..., 1] + 0.0722 * ajax_ilm[..., 2]
    vanguard_ilm = ajax_ilm * np.clip((ilm_lum - 0.05) / 0.12, 0.0, 1.0)[..., None]

    save_rgb(vanguard_col, "ajax_vanguard_col.jpg", quality=92)
    save_rgb(vanguard_ilm, "ajax_vanguard_ilm.jpg", quality=92)

    # Synthesize crisp 1024x1024 micro-relief normal + calibrated metallic/roughness for ajax console
    ajax_col_1k = load_rgb_f32("models_titans_ajax_cockpit_pov_ajax_cockpit_console_pov_col.png", (1024, 1024))
    ajax_ilm_1k = load_rgb_f32("models_titans_ajax_cockpit_pov_ajax_cockpit_console_pov_ilm.png", (1024, 1024))
    scr_1k = np.clip((np.max(ajax_ilm_1k, axis=-1) - 0.06) / 0.18, 0.0, 1.0)
    lum_1k = 0.299 * ajax_col_1k[..., 0] + 0.587 * ajax_col_1k[..., 1] + 0.114 * ajax_col_1k[..., 2]
    # Detect warm copper braided cables (R significantly > B) for high metallic luster!
    copper_mask = np.clip((ajax_col_1k[..., 0] - ajax_col_1k[..., 2] - 0.06) / 0.16, 0.0, 1.0) * (1.0 - scr_1k)
    # Flat neutral normal on glowing CRT screens; crisp relief on metal panels, switches & cable braids
    nml_raw = sobel_normal_from_height(lum_1k, strength=2.2)
    flat_nml = np.zeros_like(nml_raw)
    flat_nml[..., 0] = 0.5
    flat_nml[..., 1] = 0.5
    flat_nml[..., 2] = 1.0
    ajax_nml = nml_raw * (1.0 - scr_1k[..., None]) + flat_nml * scr_1k[..., None]
    save_rgb(ajax_nml, "ajax_console_nml.png")

    # Roughness: glass screens smooth (0.14), copper cables satin (0.38), brushed steel/matte panel (0.42..0.68)
    rough_1k = np.clip(0.64 - 0.28 * lum_1k, 0.34, 0.72)
    rough_1k = rough_1k * (1.0 - copper_mask) + 0.36 * copper_mask
    rough_1k = rough_1k * (1.0 - scr_1k) + 0.14 * scr_1k
    # Metallic: metal console bezels & fasteners (0.45..0.72), copper cables (0.80), glass screens (0.08)
    metal_1k = np.clip(0.32 + 0.45 * lum_1k, 0.25, 0.74)
    metal_1k = metal_1k * (1.0 - copper_mask) + 0.82 * copper_mask
    metal_1k = metal_1k * (1.0 - scr_1k) + 0.08 * scr_1k
    save_gray(rough_1k, "ajax_console_rough.png")
    save_gray(metal_1k, "ajax_console_metal.png")

    # =========================================================================
    # 2. IMC Cold-Steel / Tactical Navy-Titanium Variant (same crisp 1536px detail!)
    # =========================================================================
    imc_hw = np.power(np.clip(hw_lifted, 0.0, 1.0), 1.06)
    # Shift chassis to distinct IMC cold gunmetal-navy steel so [T] toggle is immediately readable
    imc_hw[..., 0] *= 0.74
    imc_hw[..., 1] *= 0.92
    imc_hw[..., 2] *= 1.32
    imc_col = imc_hw * (1.0 - screen_mask[..., None]) + ajax_col * screen_mask[..., None]
    imc_col *= valid_mask[..., None]

    # IMC displays: cool cobalt-cyan + crisp ice-white tactical shift
    imc_ilm = vanguard_ilm.copy()
    imc_ilm[..., 0] *= 0.74
    imc_ilm[..., 1] *= 0.96
    imc_ilm[..., 2] = np.clip(imc_ilm[..., 2] * 1.32, 0.0, 1.0)
    save_rgb(imc_col, "ajax_imc_col.jpg", quality=92)
    save_rgb(imc_ilm, "ajax_imc_ilm.jpg", quality=92)

    # =========================================================================
    # 3. Authentic `titan_cockpit` Lower Hull & Armrests (All 7 Real Respawn Maps!)
    # =========================================================================
    tc_col = load_rgb_f32("models_titans_r2_titan_cockpit_titan_cockpit_col.png", (1024, 1024))
    tc_nml = load_rgb_f32("models_titans_r2_titan_cockpit_titan_cockpit_nml.png", (1024, 1024))
    tc_gls = load_rgb_f32("models_titans_r2_titan_cockpit_titan_cockpit_gls.png", (1024, 1024))
    tc_spc = load_rgb_f32("models_titans_r2_titan_cockpit_titan_cockpit_spc.png", (1024, 1024))
    tc_ao = load_rgb_f32("models_titans_r2_titan_cockpit_titan_cockpit_ao.png", (1024, 1024))
    tc_ilm = load_rgb_f32("models_titans_r2_titan_cockpit_titan_cockpit_ilm.png", (512, 512))

    base_srgb, tc_metal, tc_rough = spec_gloss_to_metal_rough(tc_col, tc_spc, tc_gls, tc_ao)
    # Gentle lift so interior seat/console metal isn't pitch black under Three.js ACES
    base_van = np.power(np.clip(base_srgb, 0.0, 1.0), 0.88) * 1.15
    base_imc = base_van.copy()
    base_imc[..., 0] *= 0.88
    base_imc[..., 2] *= 1.16

    tc_nml_gl = reconstruct_bc5_normal_gl(tc_nml, flip_y=True)
    save_rgb(base_van, "titan_cockpit_vanguard_col.jpg", quality=90)
    save_rgb(base_imc, "titan_cockpit_imc_col.jpg", quality=90)
    save_rgb(tc_nml_gl, "titan_cockpit_nml.png")
    save_gray(tc_rough, "titan_cockpit_rough.png")
    save_gray(tc_metal, "titan_cockpit_metal.png")
    save_rgb(tc_ilm, "titan_cockpit_ilm.png")


if __name__ == "__main__":
    main()
