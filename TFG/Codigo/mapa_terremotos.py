import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import Normalize

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("[AVISO] Instala cartopy ('pip install cartopy') para máxima resolución costera.")


def buscar_archivo_proyecto(nombre_archivo: str) -> str:
    """
    Busca un archivo en el directorio del script, en la carpeta padre o recursivamente dentro del proyecto.
    """
    directorio_script = Path(__file__).resolve().parent
    posibles_rutas = [
        directorio_script / nombre_archivo,
        directorio_script.parent / nombre_archivo,
        directorio_script.parent / "Datos" / nombre_archivo,
        directorio_script.parent / "datos" / nombre_archivo,
        directorio_script.parent / "data" / nombre_archivo,
    ]
    for ruta in posibles_rutas:
        if ruta.exists():
            return str(ruta)

    encontrados = list(directorio_script.parent.rglob(nombre_archivo))
    if encontrados:
        return str(encontrados[0])

    return nombre_archivo


def cargar_catalogo_scedc(ruta_archivo: str) -> pd.DataFrame:
    """
    Carga y limpia el catálogo sísmico en formato SCEDC (SearchResults.txt).
    """
    if not os.path.exists(ruta_archivo):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_archivo}")

    columnas = [
        "FECHA", "HORA", "ET", "GT", "mag", "M_TIPO",
        "lat", "lon", "depth", "Q", "EVID", "NPH", "NGRM"
    ]

    df = pd.read_csv(
        ruta_archivo,
        sep=r"\s+",
        names=columnas,
        comment="#",
        engine="python",
        on_bad_lines="skip"
    )

    for col in ["mag", "lat", "lon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["mag", "lat", "lon"]).copy()

    df["datetime"] = pd.to_datetime(
        df["FECHA"].astype(str) + " " + df["HORA"].astype(str),
        format="%Y/%m/%d %H:%M:%S.%f",
        errors="coerce"
    )
    df = df.dropna(subset=["datetime"]).copy()

    # Ordenar cronológicamente para que los eventos más recientes se dibujen encima
    return df.sort_values("datetime", ascending=True).reset_index(drop=True)


def cargar_fallas_geojson(ax, filepath="fallas.geojson", color='#16A085', linewidth=0.85, alpha=0.8):
    """
    Carga y dibuja las fallas geológicas desde un archivo GeoJSON si está disponible.
    """
    ruta_fallas = buscar_archivo_proyecto(filepath)
    if not os.path.exists(ruta_fallas):
        return False
    try:
        with open(ruta_fallas, "r", encoding="utf-8") as f:
            data = json.load(f)
        kw = {"transform": ccrs.PlateCarree()} if HAS_CARTOPY else {}
        for feature in data.get("features", []):
            geom = feature.get("geometry", {})
            gtype = geom.get("type")
            coords = geom.get("coordinates", [])
            if gtype == "LineString":
                ax.plot([c[0] for c in coords], [c[1] for c in coords], color=color, lw=linewidth, alpha=alpha, zorder=2, **kw)
            elif gtype == "MultiLineString":
                for line in coords:
                    ax.plot([c[0] for c in line], [c[1] for c in line], color=color, lw=linewidth, alpha=alpha, zorder=2, **kw)
        return True
    except Exception:
        return False


def generar_mapa_sismicidad_temporal(
    df_raw: pd.DataFrame,
    Mc: float = 3.0,
    output_filename: str = "mapa_sismicidad_temporal_TFG.png"
):
    """
    Genera el mapa de sismicidad (M >= Mc) con estilo cartográfico TFG:
    - Color: escala de frío (azul) a cálido (rojo) según el avance del tiempo.
    - Tamaño del círculo: creciente según la magnitud (sin relación con la profundidad).
    """
    lon_min, lon_max = -119.5, -114.5
    lat_min, lat_max = 31.8, 37.2

    print(f"[1/3] Filtrando catálogo para M >= {Mc} y región del Sur de California...")
    df = df_raw[
        (df_raw['mag'] >= Mc) &
        (df_raw['lon'] >= lon_min) & (df_raw['lon'] <= lon_max) &
        (df_raw['lat'] >= lat_min) & (df_raw['lat'] <= lat_max)
    ].copy().sort_values("datetime", ascending=True).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No hay eventos con M >= {Mc} dentro del área seleccionada.")

    print(f"[2/3] Maquetando mapa con {len(df)} eventos (color = tiempo, tamaño = magnitud)...")
    fig = plt.figure(figsize=(10.5, 11), dpi=300)
    fig.patch.set_facecolor('white')

    if HAS_CARTOPY:
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

        # Capas geográficas de alta resolución (10m) idénticas al diseño TFG
        ocean_10m = cfeature.NaturalEarthFeature('physical', 'ocean', '10m', facecolor='#D4E6F1', edgecolor='none')
        land_10m = cfeature.NaturalEarthFeature('physical', 'land', '10m', facecolor='#FAFAFA', edgecolor='none')
        coast_10m = cfeature.NaturalEarthFeature('physical', 'coastline', '10m', facecolor='none', edgecolor='#2C3E50', linewidth=1.1)
        borders_10m = cfeature.NaturalEarthFeature('cultural', 'admin_0_boundary_lines_land', '10m', facecolor='none', edgecolor='#7F8C8D', linestyle='--', linewidth=1.0)
        states_10m = cfeature.NaturalEarthFeature('cultural', 'admin_1_states_provinces_lines', '10m', facecolor='none', edgecolor='#7F8C8D', linestyle=':', linewidth=0.9)

        ax.add_feature(ocean_10m, zorder=0)
        ax.add_feature(land_10m, zorder=0)
        ax.add_feature(coast_10m, zorder=2)
        ax.add_feature(borders_10m, zorder=2)
        ax.add_feature(states_10m, zorder=2)
        kw_geo = {"transform": ccrs.PlateCarree()}
    else:
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_facecolor('#FAFAFA')
        kw_geo = {}

    # Fallas geológicas
    tiene_fallas = cargar_fallas_geojson(ax, filepath="fallas.geojson")
    if tiene_fallas:
        ax.plot([], [], color='#16A085', lw=1.2, label='Fallas Principales')

    # Escala de tamaños: crece con la magnitud (independiente de la profundidad)
    def calcular_tamano(mag):
        return 8.0 * np.exp(1.05 * (mag - Mc))

    sizes = calcular_tamano(df['mag'].values)

    # Escala temporal: convierte fechas a valores numéricos para mapear frío -> cálido
    tiempos_num = mdates.date2num(df['datetime'])
    norm_tiempo = Normalize(vmin=tiempos_num.min(), vmax=tiempos_num.max())

    # Graficar los terremotos: color = tiempo (coolwarm: azul frío -> rojo cálido), tamaño = magnitud
    scatter = ax.scatter(
        df['lon'],
        df['lat'],
        s=sizes,
        c=tiempos_num,
        cmap='coolwarm',
        norm=norm_tiempo,
        edgecolors='#1C2833',
        linewidths=0.45,
        alpha=0.82,
        zorder=5,
        **kw_geo
    )

    # Barra de color temporal (frío -> cálido conforme avanza el tiempo)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.72, pad=0.03, aspect=28)
    cbar.set_label('Evolución Temporal (Frío: más antiguo → Cálido: más reciente)', fontsize=9.5, fontweight='bold', color='#2C3E50')
    loc_fechas = mdates.AutoDateLocator(minticks=5, maxticks=10)
    cbar.ax.yaxis.set_major_locator(loc_fechas)
    cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    cbar.ax.tick_params(labelsize=8.5)

    # Destacar con etiqueta los grandes sismos (M >= 6.5) presentes en el catálogo
    grandes_sismos = df[df['mag'] >= 6.5].sort_values('mag', ascending=False)
    offsets_etiquetas = [(-1.35, 0.25), (0.22, -0.25), (0.22, 0.18), (-1.45, -0.25), (0.20, 0.30)]
    for i, (_, row) in enumerate(grandes_sismos.iterrows()):
        anio = row['datetime'].year
        dx, dy = offsets_etiquetas[i % len(offsets_etiquetas)]
        ax.annotate(
            f"M{row['mag']:.1f} ({anio})",
            xy=(row['lon'], row['lat']),
            xytext=(row['lon'] + dx, row['lat'] + dy),
            fontsize=8.0, fontweight='bold', color='#7B241C',
            bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B", lw=0.9, alpha=0.92),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.12", color='#C0392B', lw=0.9),
            zorder=9, **kw_geo
        )

    # Leyenda de tamaños según magnitud
    magnitudes_ref = [3.0, 4.0, 5.0, 6.0, 7.0]
    for m_ref in magnitudes_ref:
        ax.scatter(
            [], [],
            s=calcular_tamano(m_ref),
            facecolors='#AED6F1',
            edgecolors='#1C2833',
            linewidths=0.6,
            label=f'Magnitud $M = {m_ref:.1f}$'
        )

    # Ciudades y etiquetas geográficas idénticas al mapa de referencia
    ciudades = [
        {"nombre": "Los Angeles", "lat": 34.05, "lon": -118.25},
        {"nombre": "San Diego",   "lat": 32.71, "lon": -117.16},
        {"nombre": "Mexicali",    "lat": 32.66, "lon": -115.46}
    ]
    for c in ciudades:
        ax.scatter(c['lon'], c['lat'], s=22, color='#2C3E50', marker='s', zorder=7, **kw_geo)
        ax.text(c['lon'] + 0.08, c['lat'] - 0.09, c['nombre'], fontsize=8.5, fontweight='bold', color='#2C3E50', zorder=8, **kw_geo)

    ax.text(-115.1, 32.22, "M É X I C O", fontsize=9.5, fontweight='bold', color='#7F8C8D', **kw_geo)
    ax.text(-115.1, 32.65, "C A L I F O R N I A", fontsize=9.5, fontweight='bold', color='#7F8C8D', **kw_geo)
    ax.text(-116.2, 36.6, "N E V A D A", fontsize=9.5, fontweight='bold', color='#7F8C8D', **kw_geo)

    # Flecha Norte y Escala de 100 km
    ax.annotate('N', xy=(-119.1, 36.8), xytext=(-119.1, 36.3),
                ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#2C3E50',
                arrowprops=dict(facecolor='#2C3E50', width=1.8, headwidth=6.5), zorder=9, **kw_geo)
    ax.plot([-119.0, -117.9], [32.1, 32.1], color='#2C3E50', lw=2.5, zorder=9, **kw_geo)
    ax.text(-118.45, 32.18, "100 km", ha='center', fontsize=8.0, fontweight='bold', color='#2C3E50', zorder=9, **kw_geo)

    # Título con periodo temporal real del catálogo
    fecha_ini_str = df['datetime'].min().strftime('%Y')
    fecha_fin_str = df['datetime'].max().strftime('%Y')
    ax.set_title(
        rf'Distribución Espaciotemporal de la Sismicidad ($M \geq {Mc}$)' + '\n' +
        rf'Sur de California ({fecha_ini_str}–{fecha_fin_str}) | $N = {len(df)}$ eventos',
        fontsize=11.5, fontweight='bold', color='#2C3E50', pad=12
    )

    if HAS_CARTOPY:
        gl = ax.gridlines(draw_labels=True, linestyle=':', color='#B0BEC5', alpha=0.6, zorder=1)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 9.5}
        gl.ylabel_style = {'size': 9.5}
        ax.text(0.5, -0.055, 'Longitud (°O)', va='bottom', ha='center', rotation='horizontal',
                transform=ax.transAxes, fontsize=10, fontweight='bold')
        ax.text(-0.085, 0.5, 'Latitud (°N)', va='bottom', ha='center', rotation='vertical',
                transform=ax.transAxes, fontsize=10, fontweight='bold')
    else:
        ax.grid(True, linestyle=':', color='#B0BEC5', alpha=0.6)
        ax.set_xlabel('Longitud (°O)', fontsize=10, fontweight='bold')
        ax.set_ylabel('Latitud (°N)', fontsize=10, fontweight='bold')

    leg = ax.legend(
        loc='lower left',
        title='Escala de Magnitud',
        title_fontsize=8.5,
        fontsize=8.0,
        framealpha=0.95,
        edgecolor='#BDC3C7',
        labelspacing=1.1,
        borderpad=0.8
    )
    leg.set_zorder(10)

    ruta_salida = Path(__file__).resolve().parent / output_filename
    print(f"[3/3] Guardando figura en '{ruta_salida}'...")
    plt.savefig(ruta_salida, dpi=300, bbox_inches='tight')
    print(f"[ÉXITO] Figura guardada correctamente.")
    plt.show()
    plt.close()


if __name__ == "__main__":
    ruta_catalogo = buscar_archivo_proyecto("SearchResults.txt")
    df_raw = cargar_catalogo_scedc(ruta_catalogo)
    generar_mapa_sismicidad_temporal(df_raw, Mc=3.0, output_filename="mapa_sismicidad_temporal_TFG.png")