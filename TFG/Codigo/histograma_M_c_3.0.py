# =====================================================================
# FIGURA 3: HISTOGRAMA BIMODAL 3 PANELES (M>=2, M>=3, M>=4)
# =====================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from main import buscar_archivo_catalogo, cargar_catalogo_scedc
    from Zaliapin import calcular_zaliapin_nn
    from seismology_laws import fit_gutenberg_richter
except ImportError:
    pass

def generar_figura3_tres_paneles(df_events, output_filename="figura_3_histograma_3_paneles.png"):
    """
    Genera los 3 histogramas apilados (M>=2, M>=3, M>=4) ajustando el eje X a [-9, 3]
    e incluyendo las etiquetas de las dos poblaciones diferenciadas en la zona superior.
    """
    magnitudes = [2.0, 3.0, 4.0]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 11), sharex=True, dpi=300)
    
    bins_range = np.linspace(-9, 3, 50)
    
    for i, (ax, mc) in enumerate(zip(axes, magnitudes)):
        df_m = df_events[df_events['mag'] >= mc].copy()

        if 'log10_eta' not in df_m.columns:
            a_cat, b_cat = fit_gutenberg_richter(df_m['mag'].values, Mc=mc)
            b_val = b_cat if not np.isnan(b_cat) else 1.0
            df_m = calcular_zaliapin_nn(df_m, b=b_val, d=1.6, m0=mc)

        df_m = df_m.dropna(subset=['log10_eta'])
        log10_eta = df_m['log10_eta'].values

        # Histograma
        ax.hist(log10_eta, bins=bins_range, color='#4A6572', edgecolor='white', linewidth=0.5, alpha=0.85)

        # Sombreado de poblaciones
        ax.axvspan(-9, -5.0, color='#FADBD8', alpha=0.3, zorder=0)
        ax.axvspan(-5.0, 3, color='#D4EFDF', alpha=0.3, zorder=0)
        
        # Umbral de corte en -5.0
        ax.axvline(x=-5.0, color='#900C3F', linestyle='--', linewidth=1.2)

        # Texto para diferenciar las dos poblaciones (en el primer panel)
        if i == 0:
            # Población Agrupada (zona rosa, centrada aprox en x=-7.0)
            ax.text(-7.0, ax.get_ylim()[1] * 1.03, 
                    "Población Agrupada\n(Réplicas / Enjambres)", 
                    color='#900C3F', fontsize=10, fontweight='bold', 
                    ha='center', va='bottom')
            
            # Población Independiente (zona verde, centrada aprox en x=-1.0)
            ax.text(-1.0, ax.get_ylim()[1] * 1.03, 
                    "Población Independiente\n(Sismicidad de Fondo)", 
                    color='#1E6B38', fontsize=10, fontweight='bold', 
                    ha='center', va='bottom')

        # Cuadro de texto con m y N
        ax.text(0.04, 0.70, f"$m \\geq {int(mc)}$\n$N = {len(df_m):,}$", 
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BDC3C7", alpha=0.9))

        ax.set_ylabel('Número de eventos', fontsize=10, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.5)

    # Configuración del eje X en [-9, 3]
    axes[-1].set_xlim(-9, 3)
    axes[-1].set_xlabel(r'Distancia al vecino más cercano, $\log_{10}\eta^*$', fontsize=11, fontweight='bold')

    # Título principal con rango [-9, +3]
    fig.suptitle(r'Figura 3: Distribución Bimodal de $\log_{10}\eta^*$ en Rango [-9, +3]' + '\n' +
                 r'Catálogo del Sur de California (SCEDC) | Umbral de Corte $\log_{10}\eta_0 = -5.0$', 
                 fontsize=11.5, fontweight='bold', y=0.98)

    # Espaciado para evitar solapamientos entre título, etiquetas y subplots
    plt.subplots_adjust(top=0.91, bottom=0.07, left=0.12, right=0.96, hspace=0.15)
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"[ÉXITO] Figura de 3 paneles guardada como '{output_filename}'")
    plt.close()

if __name__ == "__main__":
    path = buscar_archivo_catalogo()
    if os.path.exists(path):
        df_raw = cargar_catalogo_scedc(path)
        generar_figura3_tres_paneles(df_raw)
    else:
        print(f"[ERROR] No se encontró el catálogo en '{path}'.")