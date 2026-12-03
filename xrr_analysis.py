from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import differential_evolution, least_squares
from scipy.signal import find_peaks


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
LAMBDA_NM = 0.15406
R_E_NM = 2.8179403262e-6
N_A = 6.02214076e23

plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
    }
)


def load_tsv(name: str):
    return np.genfromtxt(DATA / name, names=True, delimiter="\t", encoding="utf-8")


def mass_density_to_delta(rho_g_cm3: float, z: float, atomic_mass: float) -> float:
    electron_density_nm3 = rho_g_cm3 * 1e-21 / atomic_mass * N_A * z
    return R_E_NM * LAMBDA_NM**2 * electron_density_nm3 / (2 * np.pi)


DELTA_SI = mass_density_to_delta(2.329, 14.0, 28.0855)
BETA_SI = 1.73e-7


def parratt_carbon_si(
    theta_deg: np.ndarray,
    thickness_nm: float,
    rho_g_cm3: float,
    sigma_surface_nm: float,
    sigma_interface_nm: float,
    angle_offset_deg: float = 0.0,
    footprint_deg: float = 0.0,
    resolution_deg: float = 0.0,
) -> np.ndarray:
    theta_deg = np.asarray(theta_deg, dtype=float)
    theta = np.deg2rad(np.maximum(theta_deg + angle_offset_deg, 1e-6))
    k0 = 2 * np.pi / LAMBDA_NM
    delta_c = mass_density_to_delta(rho_g_cm3, 6.0, 12.011)
    beta_c = 1.0e-8 * rho_g_cm3 / 2.0

    kz0 = k0 * np.sqrt(np.sin(theta) ** 2 + 0j)
    kz1 = k0 * np.sqrt(np.sin(theta) ** 2 - 2 * delta_c + 2j * beta_c)
    kz2 = k0 * np.sqrt(np.sin(theta) ** 2 - 2 * DELTA_SI + 2j * BETA_SI)

    r01 = (kz0 - kz1) / (kz0 + kz1)
    r12 = (kz1 - kz2) / (kz1 + kz2)
    r01 *= np.exp(-2 * kz0 * kz1 * sigma_surface_nm**2)
    r12 *= np.exp(-2 * kz1 * kz2 * sigma_interface_nm**2)

    phase = np.exp(2j * kz1 * thickness_nm)
    amp = (r01 + r12 * phase) / (1 + r01 * r12 * phase)
    reflectivity = np.abs(amp) ** 2

    if footprint_deg > 0:
        fp = np.minimum(1.0, np.sin(theta) / np.sin(np.deg2rad(footprint_deg)))
        reflectivity *= fp
    if resolution_deg > 0 and len(theta_deg) > 2:
        step = float(np.median(np.diff(theta_deg)))
        if step > 0:
            reflectivity = gaussian_filter1d(reflectivity, resolution_deg / step, mode="nearest")
    return reflectivity


def model_percent(theta, p, *, with_footprint=False):
    d, rho, sig_s, sig_i, offset, scale, background, resolution = p[:8]
    footprint = p[8] if with_footprint else 0.0
    return scale * parratt_carbon_si(
        theta,
        d,
        rho,
        sig_s,
        sig_i,
        angle_offset_deg=offset,
        footprint_deg=footprint,
        resolution_deg=resolution,
    ) + background


def fit_one(theta, y, bounds, seed, *, with_footprint=False, fit_max_angle=None):
    mask = np.isfinite(theta) & np.isfinite(y) & (y > 0)
    if fit_max_angle is not None:
        mask &= theta <= fit_max_angle
    xfit = theta[mask]
    yfit = y[mask]
    floor = max(2e-4, np.percentile(yfit, 2) * 0.15)

    def residuals(p):
        calc = model_percent(xfit, p, with_footprint=with_footprint)
        return np.log10(np.maximum(calc, floor)) - np.log10(np.maximum(yfit, floor))

    def objective(p):
        r = residuals(p)
        return float(np.mean(np.minimum(r * r, 4.0)))

    de = differential_evolution(
        objective,
        bounds,
        seed=seed,
        popsize=14,
        maxiter=420,
        tol=2e-8,
        polish=False,
        workers=1,
        updating="immediate",
    )
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    ls = least_squares(residuals, de.x, bounds=(lower, upper), max_nfev=6000)
    p = ls.x
    calc_all = model_percent(theta, p, with_footprint=with_footprint)
    rms_log = float(np.sqrt(np.mean(residuals(p) ** 2)))
    return p, calc_all, rms_log


def peak_thickness(theta, y):
    mask = np.isfinite(theta) & np.isfinite(y) & (y > 0)
    theta = theta[mask]
    y = y[mask]
    log_y = np.log10(y)
    peaks, _ = find_peaks(log_y, prominence=0.15, distance=max(2, int(0.08 / np.median(np.diff(theta)))))
    peaks = peaks[theta[peaks] > 0.25]
    peaks = peaks[theta[peaks] <= 1.50]
    if len(peaks) < 2:
        return np.nan, theta[peaks]
    th = np.deg2rad(theta[peaks])
    qz = 4 * np.pi * np.sin(th) / LAMBDA_NM
    dq = np.polyfit(np.arange(len(qz)), qz, 1)[0]
    return float(2 * np.pi / dq), theta[peaks]


def main():
    thin = load_tsv("Thin_film.txt")
    thick = load_tsv("Thick_Film.txt")
    different = load_tsv("Thick_Film_Different.txt")

    x_thin = thin["A"]
    y_thin = thin["B"]
    x_thick = thick["Theta"]
    y_thick = thick["Thick"]
    x_diff = different["A"]

    # d, rho, sigma_s, sigma_i, offset, scale, background, resolution
    thin_bounds = [
        (20, 36),
        (0.8, 1.6),
        (0.0, 1.5),
        (0.0, 1.5),
        (-0.012, 0.012),
        (85, 125),
        (1e-5, 0.006),
        (0.0, 0.012),
    ]
    p_thin, fit_thin, err_thin = fit_one(
        x_thin, y_thin, thin_bounds, 20261126, fit_max_angle=1.30
    )

    thick_bounds = [
        (100, 2500),
        (0.8, 1.6),
        (0.0, 2.0),
        (0.0, 2.0),
        (-0.010, 0.010),
        (90, 110),
        (0.0, 0.8),
        (0.0, 0.008),
    ]
    p_thick, fit_thick, err_thick = fit_one(x_thick, y_thick, thick_bounds, 20261127)

    diff_results = {}
    diff_fits = {}
    for idx, label in enumerate(["B", "C", "D", "E", "F", "G"]):
        y = different[label]
        m = np.isfinite(x_diff) & np.isfinite(y)
        x = x_diff[m]
        yy = y[m]
        bounds = [
            (100, 2200),
            (0.8, 1.6),
            (0.0, 2.0),
            (0.0, 2.0),
            (-0.010, 0.010),
            (90, 110),
            (0.0, 1.0),
            (0.0, 0.008),
            (0.115, 0.175),
        ]
        p, calc, err = fit_one(x, yy, bounds, 20261200 + idx, with_footprint=True)
        diff_results[label] = {"params": p.tolist(), "rms_log": err}
        diff_fits[label] = (x, yy, calc)

    peak_d, peak_pos = peak_thickness(x_thin, y_thin)

    results = {
        "wavelength_nm": LAMBDA_NM,
        "thin": {"params": p_thin.tolist(), "rms_log": err_thin, "peak_d_nm": peak_d, "peak_positions_deg": peak_pos.tolist()},
        "thick": {"params": p_thick.tolist(), "rms_log": err_thick},
        "different": diff_results,
        "parameter_order": [
            "thickness_nm",
            "density_g_cm3",
            "surface_roughness_nm",
            "interface_roughness_nm",
            "angle_offset_deg",
            "scale_percent",
            "background_percent",
            "resolution_deg",
            "footprint_deg_if_present",
        ],
    }
    (OUT / "fit_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Figure 3-1: overall data
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    m = y_thin > 0
    axes[0].semilogy(x_thin[m], y_thin[m], color="#1f4e79", lw=1.4)
    axes[0].set_title("(a) 薄碳膜")
    axes[1].plot(x_thick, y_thick, color="#c55a11", lw=1.4)
    axes[1].set_title("(b) 厚碳膜")
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, 6))
    for color, label in zip(colors, ["B", "C", "D", "E", "F", "G"]):
        y = different[label]
        m = np.isfinite(x_diff) & np.isfinite(y)
        axes[2].plot(x_diff[m], y[m], lw=1.1, label=label, color=color)
    axes[2].set_title("(c) B-G不同厚度碳膜")
    axes[2].legend(ncol=2, frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel("入射角 θ (°)")
        ax.set_ylabel("归一化反射率 (%)")
        ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "figure_3_1_overall.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3-2: thin fit + residual
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.2, 5.5), sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    m = y_thin > 0
    ax.semilogy(x_thin[m], y_thin[m], "o", ms=2.5, mfc="white", mec="#444444", mew=0.6, label="实验数据")
    ax.semilogy(x_thin[m], fit_thin[m], color="#c00000", lw=1.4, label="Parratt拟合")
    ax.set_ylabel("归一化反射率 (%)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.22)
    residual = np.log10(np.maximum(y_thin[m], 2e-4)) - np.log10(np.maximum(fit_thin[m], 2e-4))
    axr.axhline(0, color="black", lw=0.7)
    axr.plot(x_thin[m], residual, color="#1f4e79", lw=0.9)
    axr.set_xlabel("入射角 θ (°)")
    axr.set_ylabel("对数残差")
    axr.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "figure_3_2_thin_fit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3-3: thin vs thick, and thick fit
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    m = y_thin > 0
    axes[0].semilogy(x_thin[m], y_thin[m], lw=1.3, label="薄碳膜", color="#1f4e79")
    axes[0].semilogy(x_thick, y_thick, lw=1.3, label="厚碳膜", color="#c55a11")
    axes[0].set_xlim(0.09, 0.40)
    axes[0].legend(frameon=False)
    axes[0].set_title("(a) 低角区曲线比较")
    axes[1].semilogy(x_thick, y_thick, "o", ms=2.2, mfc="white", mec="#444444", mew=0.5, label="实验数据")
    axes[1].semilogy(x_thick, fit_thick, lw=1.4, color="#c00000", label="Parratt拟合")
    axes[1].legend(frameon=False)
    axes[1].set_title("(b) 厚碳膜拟合")
    for ax in axes:
        ax.set_xlabel("入射角 θ (°)")
        ax.set_ylabel("归一化反射率 (%)")
        ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "figure_3_3_thick_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3-4: all different-thickness curves and fits
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.5), sharex=True, sharey=True)
    for ax, label, color in zip(axes.ravel(), ["B", "C", "D", "E", "F", "G"], colors):
        x, yy, calc = diff_fits[label]
        ax.semilogy(x, yy, "o", ms=1.8, mfc="white", mec=color, mew=0.45)
        ax.semilogy(x, calc, color="#c00000", lw=1.1)
        ax.set_title(label)
        ax.grid(alpha=0.20)
    for ax in axes[-1, :]:
        ax.set_xlabel("入射角 θ (°)")
    for ax in axes[:, 0]:
        ax.set_ylabel("归一化反射率 (%)")
    handles = [
        plt.Line2D([], [], marker="o", ls="none", mfc="white", mec="#444444", ms=4, label="实验数据"),
        plt.Line2D([], [], color="#c00000", lw=1.2, label="Parratt拟合"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "figure_3_4_different_fits.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
