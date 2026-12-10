# =====================================================================
# CÁLCULO Y GRAFICACIÓN DE LA LEY DE GUTENBERG-RICHTER (GR_Mc.py)
# =====================================================================
import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# 1. ESTIMACIÓN AUTOMÁTICA DE Mc (GFT y MAXC)
# =====================================================================
def estimar_mc_maxc(mags, bin_width=0.1, correction=0.3):
    """
    Estima Mc mediante el método de Máxima Curvatura (MAXC) con corrección.
    """
    min_m = np.floor(mags.min() * 10) / 10
    max_m = np.ceil(mags.max() * 10) / 10
    bins = np.arange(min_m - bin_width / 2.0, max_m + 1.5 * bin_width, bin_width)

    counts, bin_edges = np.histogram(mags, bins=bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    idx_max = np.argmax(counts)
    mc_estimada = bin_centers[idx_max] + correction
    return round(float(mc_estimada), 1)


def estimar_mc_gft(mags, bin_width=0.1, threshold=0.95):
    """
    Estima Mc mediante Goodness-of-Fit (Wiemer & Wyss, 2000).
    Busca la menor magnitud a partir de la cual el modelo lineal G-R
    explica al menos el 95% (threshold=0.95) de la distribución acumulada.
    """
    min_m = np.floor(mags.min() * 10) / 10
    max_m = np.ceil(mags.max() * 10) / 10
    bins = np.arange(min_m - bin_width / 2.0, max_m + 1.5 * bin_width, bin_width)

    counts, bin_edges = np.histogram(mags, bins=bins)
    bin_centers = np.round(0.5 * (bin_edges[:-1] + bin_edges[1:]), 2)

    # Empezar búsqueda desde el pico de frecuencia discreta (MAXC) hacia arriba
    idx_start = np.argmax(counts)
    best_mc = bin_centers[idx_start]

    for idx in range(idx_start, len(bin_centers)):
        mc_cand = bin_centers[idx]
        m_min = mc_cand - bin_width / 2.0
        mags_sub = mags[mags >= m_min]
        n_total = len(mags_sub)

        if n_total < 50:
            break

        # Ajuste Aki-Utsu sobre el umbral exacto m_min
        mean_mag = np.mean(mags_sub)
        b_cand = np.log10(np.e) / (mean_mag - m_min)
        a_cand = np.log10(n_total) + b_cand * m_min

        # Evaluar bondad de ajuste en todos los bins >= mc_cand
        eval_m = bin_centers[bin_centers >= mc_cand]
        obs_cum = np.array([np.sum(mags >= (m - bin_width / 2.0)) for m in eval_m])
        syn_cum = 10 ** (a_cand - b_cand * (eval_m - bin_width / 2.0))

        # Residual relativo L1 (Wiemer & Wyss, 2000)
        residual = np.sum(np.abs(obs_cum - syn_cum)) / np.sum(obs_cum)
        gft_value = 1.0 - residual

        if gft_value >= threshold:
            best_mc = mc_cand
            break

    return round(float(best_mc), 1)


# =====================================================================
# 2. AJUSTE DE GUTENBERG-RICHTER (Aki-Utsu MLE)
# =====================================================================
def fit_gutenberg_richter(magnitudes, Mc=None, bin_width=0.1, metodo_mc="gft"):
    """
    Calcula 'a' y 'b' de Gutenberg-Richter: log10(N >= M) = a - b*M
    alineado exactamente con los bordes de los bins acumulados.
    """
    mags = np.asarray(magnitudes, dtype=float)
    mags = mags[~np.isnan(mags)]

    if len(mags) == 0:
        raise ValueError("El catálogo no contiene datos de magnitud válidos.")

    # 1. Determinar Mc automáticamente si no se fuerza
    if Mc is None:
        if str(metodo_mc).lower() == "gft":
            Mc = estimar_mc_gft(mags, bin_width=bin_width, threshold=0.95)
        else:
            Mc = estimar_mc_maxc(mags, bin_width=bin_width, correction=0.3)

    # 2. Umbral inferior real del bin correspondiente a Mc
    m_min = Mc - bin_width / 2.0
    mags_complete = mags[mags >= m_min]
    N_total = len(mags_complete)

    if N_total < 10:
        print(f"[Aviso] Muy pocos eventos ({N_total}) por encima de Mc = {Mc:.1f}.")
        return np.nan, np.nan, Mc, np.nan, np.nan, N_total

    # 3. Estimador de Máxima Verosimilitud (Aki-Utsu)
    mean_mag = np.mean(mags_complete)
    b_val = np.log10(np.e) / (mean_mag - m_min)
    # Error estándar de Shi & Bolt (1982)
    b_std = 2.30 * (b_val ** 2) * np.sqrt(np.sum((mags_complete - mean_mag) ** 2) / (N_total * (N_total - 1)))

    # 4. Parámetro 'a' consistente con N(>= m_min) = 10^(a - b * m_min)
    a_val = np.log10(N_total) + b_val * m_min
    a_std = np.sqrt(((np.log10(np.e)) ** 2 / N_total) + (m_min * b_std) ** 2)

    return a_val, b_val, Mc, a_std, b_std, N_total


# =====================================================================
# 3. GRAFICACIÓN
# =====================================================================
def graficar_gutenberg_richter(
    magnitudes,
    Mc=None,
    bin_width=0.1,
    metodo_mc="gft",
    output_fig="figura_gutenberg_richter.png",
):
    """Genera la gráfica de Gutenberg-Richter con Mc calculada y ajuste alineado."""
    mags = np.asarray(magnitudes, dtype=float)
    mags = mags[~np.isnan(mags)]

    a_val, b_val, Mc, a_std, b_std, N_total = fit_gutenberg_richter(
        mags, Mc=Mc, bin_width=bin_width, metodo_mc=metodo_mc
    )

    # Bins de magnitud alineados a décimas
    min_m = np.floor(mags.min() * 10) / 10
    max_m = np.ceil(mags.max() * 10) / 10
    bins = np.arange(min_m - bin_width / 2.0, max_m + 1.5 * bin_width, bin_width)

    counts, bin_edges = np.histogram(mags, bins=bins)
    bin_centers = np.round(0.5 * (bin_edges[:-1] + bin_edges[1:]), 2)

    # Cada punto azul en bin_centers[i] representa N(M >= bin_edges[i])
    cum_counts = np.array([np.sum(mags >= edge) for edge in bin_edges[:-1]])

    valid_disc = counts > 0
    valid_cum = cum_counts > 0

    # Rango de la recta desde Mc hasta el máximo
    # Evaluamos la recta en (m - bin_width/2) para que coincida con la definición de cada punto azul
    m_fit = np.linspace(Mc, max_m, 200)
    log_N_fit = a_val - b_val * (m_fit - bin_width / 2.0)
    N_fit = 10 ** log_N_fit

    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)
    fig.patch.set_facecolor("white")

    # Frecuencia discreta
    ax.scatter(
        bin_centers[valid_disc],
        counts[valid_disc],
        color="#E67E22",
        alpha=0.75,
        s=30,
        edgecolor="#D35400",
        lw=0.6,
        zorder=2,
        label=rf"Frecuencia Discreta ($\Delta M = {bin_width:.1f}$)",
    )

    # Frecuencia acumulada observada
    ax.scatter(
        bin_centers[valid_cum],
        cum_counts[valid_cum],
        color="#2980B9",
        s=35,
        edgecolor="#1B4F72",
        lw=0.7,
        zorder=3,
        label=r"Frecuencia Acumulada Observada $N(\geq M)$",
    )

    # Recta de ajuste Gutenberg-Richter
    label_fit = (
        rf"Ajuste MLE ($M \geq {Mc:.1f}$)" + "\n"
        rf"$\log_{{10}} N = {a_val:.2f} - {b_val:.3f}M$" + "\n"
        rf"$b = {b_val:.3f} \pm {b_std:.3f}$ ($N = {N_total:,}$)"
    )

    ax.plot(m_fit, N_fit, color="#C0392B", lw=2.2, linestyle="-", label=label_fit, zorder=4)

    # Línea vertical de Mc
    ax.axvline(
        x=Mc,
        color="#27AE60",
        linestyle="--",
        lw=1.6,
        zorder=5,
        label=rf"Magnitud de Completitud ($M_c = {Mc:.1f}$)",
    )

    ax.set_yscale("log")
    ax.set_ylim(0.7, max(cum_counts) * 2.5)
    ax.set_xlabel(r"Magnitud ($M$)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax.set_ylabel(
        r"Número Acumulado de Eventos $N(\geq M)$",
        fontsize=10.5,
        fontweight="bold",
        labelpad=6,
    )
    ax.set_title(
        rf"Distribución Magnitud-Frecuencia de Gutenberg-Richter" + "\n"
        rf"Catálogo SCEDC | $M_c = {Mc:.1f}$ | $b = {b_val:.3f} \pm {b_std:.3f}$",
        fontsize=11.5,
        fontweight="bold",
        color="#2C3E50",
        pad=10,
    )

    ax.grid(True, which="both", linestyle=":", color="#BDC3C7", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(output_fig, dpi=300)
    print(f"[ÉXITO] Gráfica guardada en '{output_fig}' con Mc = {Mc:.1f}")
    plt.close()

    return a_val, b_val, Mc, a_std, b_std, N_total


# =====================================================================
# 4. EJECUCIÓN DEL ANÁLISIS
# =====================================================================
if __name__ == "__main__":
    mags = []
    archivo_txt = r"C:\Users\jorge\OneDrive\Desktop\TFG-Terremotos\TFG\Codigo\SearchResults.txt"

    try:
        with open(archivo_txt, "r") as f:
            for line in f:
                if line.startswith("#") or line.startswith("<") or line.startswith("SCSN"):
                    continue
                parts = line.strip().split()
                if len(parts) >= 5:
                    try:
                        mags.append(float(parts[4]))
                    except ValueError:
                        pass
    except FileNotFoundError:
        print(f"[Aviso] No se encontró '{archivo_txt}'.")

    mags = np.array(mags)

    if len(mags) > 0:
        # Mc=None permite que el método GFT (95%) determine automáticamente el Mc real
        a, b, mc, a_err, b_err, n_ev = graficar_gutenberg_richter(
            magnitudes=mags,
            Mc=None,
            bin_width=0.1,
            metodo_mc="gft",
            output_fig="figura_gutenberg_richter.png",
        )

        print(
            f"Resultados finales: a = {a:.2f} ± {a_err:.2f} | b = {b:.3f} ± {b_err:.3f} | Mc = {mc:.1f} | N = {n_ev:,}"
        )