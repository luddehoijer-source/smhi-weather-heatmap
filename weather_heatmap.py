import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely import contains_xy
from scipy.interpolate import griddata

BASE_DIR = Path(__file__).resolve().parent
SMHI_ROOT = "https://opendata-download-metobs.smhi.se/api/version/1.0/parameter"

START_2025_MS = 1735689600000  # 2025-01-01 00:00:00
END_2025_MS = 1767225600000    # 2026-01-01 00:00:00

PARAM_CHOICES = {
    "1": {
        "param_id": 2,
        "label": "Lufttemperatur (dygnsmedel)",
        "unit": "°C",
        "mode": "temp",
        "left_title": "Antal minusdygn (≤ 0,0 °C)",
        "left_cbar": "Antal dygn (2025)",
        "right_title": "Längsta sammanhängande svit (≤ 0,0 °C)",
        "right_cbar": "Längsta svit (dygn)",
    },
    "2": {
        "param_id": 4,
        "label": "Vindhastighet (medelvind)",
        "unit": "m/s",
        "mode": "wind",
        "left_title": "Medelvind under 2025 (m/s)",
        "left_cbar": "Medelvind (m/s)",
        "right_title": "Antal dygn med frisk/hård vind (≥ 10 m/s)",
        "right_cbar": "Antal dygn",
    },
    "3": {
        "param_id": 5,
        "label": "Nederbördsmängd (dygnssumma)",
        "unit": "mm",
        "mode": "precip",
        "left_title": "Total uppmätt nederbörd 2025 (mm)",
        "left_cbar": "Nederbörd (mm)",
        "right_title": "Antal nederbördsdygn (> 0,0 mm)",
        "right_cbar": "Antal dygn",
    },
    "4": {
        "param_id": 8,
        "label": "Snödjup",
        "unit": "cm",
        "mode": "snow",
        "left_title": "Största uppmätta snödjup 2025 (cm)",
        "left_cbar": "Max snödjup (cm)",
        "right_title": "Antal dygn med snötäcke (> 0 cm)",
        "right_cbar": "Antal dygn",
    },
}


def prompt_parameter_choice() -> dict:
    """Frågar användaren i terminalen vilken parameter som ska visualiseras."""
    print("\nVälj vilken data du vill göra heatmap för (2025):", flush=True)
    for key, cfg in PARAM_CHOICES.items():
        print(f"  {key}. {cfg['label']} (SMHI parameter {cfg['param_id']})", flush=True)

    while True:
        val = input("Skriv en siffra (1-4) [standard: 1]: ").strip()
        if val == "":
            val = "1"
        if val in PARAM_CHOICES:
            chosen = PARAM_CHOICES[val]
            print(f"Valde: {chosen['label']}\n", flush=True)
            return chosen
        print("Ogiltigt val – skriv en siffra mellan 1 och 4.", flush=True)


def max_consecutive_condition(mask: np.ndarray) -> int:
    """Beräknar längsta sammanhängande svit av True i en boolesk array."""
    max_streak = 0
    current = 0
    for flag in mask:
        if flag:
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return max_streak


def parse_smhi_daily_csv(csv_text: str) -> pd.DataFrame | None:
    """Tolkar SMHI:s CSV-text och returnerar kolumnerna datum och värde."""
    lines = csv_text.splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines) if "Representativt dygn" in line or "Datum" in line),
        None,
    )
    if header_idx is None:
        return None

    table_text = "\n".join(lines[header_idx:])
    sep = ";" if ";" in lines[header_idx] else ","
    df = pd.read_csv(io.StringIO(table_text), sep=sep)

    date_col = next(
        (c for c in df.columns if "dygn" in str(c).lower() or "datum" in str(c).lower()),
        df.columns[0],
    )

    val_col = None
    for c in df.columns:
        if c == date_col or "kvalitet" in str(c).lower() or "tidsrum" in str(c).lower():
            continue
        series_num = pd.to_numeric(df[c], errors="coerce")
        if series_num.notna().sum() > 10:
            val_col = c
            break

    if val_col is None:
        return None

    return pd.DataFrame({
        "datum": df[date_col].astype(str).str.strip(),
        "val": pd.to_numeric(df[val_col], errors="coerce"),
    })


def compute_station_metrics(vals: pd.Series, mode: str) -> tuple[float, float] | None:
    """Beräknar (left_val, right_val) för en station beroende på vald parameter."""
    arr = vals.to_numpy(dtype=float)
    if mode == "temp":
        left_val = float((arr <= 0.0).sum())
        right_val = float(max_consecutive_condition(arr <= 0.0))
    elif mode == "wind":
        left_val = round(float(np.nanmean(arr)), 2)
        right_val = float((arr >= 10.0).sum())
    elif mode == "precip":
        left_val = round(float(np.nansum(arr)), 1)
        right_val = float((arr > 0.0).sum())
    elif mode == "snow":
        left_val = round(float(np.nanmax(arr)), 1)
        right_val = float((arr > 0.0).sum())
    else:
        return None
    return left_val, right_val


def fetch_station_2025(
    st: dict,
    param_id: int,
    mode: str,
    timeout_cfg: tuple[float, float] = (2.5, 6.0),
) -> tuple[dict | None, str | None]:
    """Hämtar och bearbetar 2025 års data för en SMHI-station."""
    st_id = st["id"]
    st_name = st["name"]
    csv_url = f"{SMHI_ROOT}/{param_id}/station/{st_id}/period/corrected-archive/data.csv"

    try:
        with requests.Session() as session:
            resp = session.get(csv_url, timeout=timeout_cfg)
            resp.raise_for_status()

        df = parse_smhi_daily_csv(resp.text)
        if df is None or df.empty:
            return None, "saknar datatabell"

        df_2025 = (
            df[df["datum"].str.startswith("2025-", na=False)]
            .dropna(subset=["val"])
            .sort_values("datum")
        )
        if len(df_2025) < 120:
            return None, f"för få giltiga dygn ({len(df_2025)})"

        metrics = compute_station_metrics(df_2025["val"], mode)
        if metrics is None:
            return None, "okänt läge"

        left_val, right_val = metrics
        return {
            "namn": st_name,
            "lat": float(st["latitude"]),
            "lon": float(st["longitude"]),
            "left_val": left_val,
            "right_val": right_val,
        }, None

    except KeyboardInterrupt:
        raise
    except (requests.RequestException, ValueError, KeyError, pd.errors.EmptyDataError) as exc:
        return None, type(exc).__name__


def select_evenly_spaced(stations: list[dict], max_stations: int | None) -> list[dict]:
    """Väljer ett jämnt fördelat urval av stationer om max_stations är satt."""
    if max_stations is None or len(stations) <= max_stations:
        return stations
    indices = np.linspace(0, len(stations) - 1, num=max_stations, dtype=int)
    return [stations[i] for i in indices]


def load_or_fetch_2025_data(
    cfg: dict,
    use_cache: bool = True,
    max_workers: int = 8,
    max_stations: int | None = 40,
) -> pd.DataFrame:
    """Läser från cache om den finns för vald parameter, annars parallellhämtar från SMHI."""
    param_id = cfg["param_id"]
    mode = cfg["mode"]
    cache_file = BASE_DIR / f"cache_2025_param_{param_id}.csv"

    if use_cache and cache_file.exists():
        try:
            cached_df = pd.read_csv(cache_file)
            if not cached_df.empty and {"namn", "lat", "lon", "left_val", "right_val"}.issubset(
                cached_df.columns
            ):
                print(f"Läste {len(cached_df)} stationer från cache ({cache_file.name}).", flush=True)
                return cached_df
        except pd.errors.EmptyDataError:
            pass

    timeout_cfg = (2.5, 6.0)
    try:
        with requests.Session() as session:
            resp = session.get(f"{SMHI_ROOT}/{param_id}.json", timeout=timeout_cfg)
            resp.raise_for_status()
            stations = resp.json()["station"]
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise RuntimeError(f"Kunde inte hämta stationslistan från SMHI: {exc}") from exc

    active_2025 = [
        st for st in stations
        if not (st.get("to", 0) < START_2025_MS or st.get("from", END_2025_MS) > END_2025_MS)
    ]
    selected_stations = select_evenly_spaced(active_2025, max_stations=max_stations)

    records = []
    skipped = 0
    total_st = len(selected_stations)
    print(f"Hämtar {cfg['label']} för {total_st} stationer...", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(fetch_station_2025, st, param_id, mode, timeout_cfg): st
                for st in selected_stations
            }
            for idx, future in enumerate(as_completed(futures), start=1):
                st = futures[future]
                try:
                    rec, skip_reason = future.result(timeout=10)
                except TimeoutError:
                    rec, skip_reason = None, "TimeoutError"

                if rec is not None:
                    records.append(rec)
                    status = f"OK ({rec['left_val']} / {rec['right_val']})"
                else:
                    skipped += 1
                    status = f"hoppad över ({skip_reason})"
                print(f"[{idx}/{total_st}] {st['name']}: {status}", flush=True)
    except KeyboardInterrupt:
        print("\nAvbrutet av användaren (Ctrl+C).", flush=True)
        raise

    res_df = pd.DataFrame(records)
    if res_df.empty:
        raise RuntimeError(
            f"Inga stationer returnerade giltig 2025-data för {cfg['label']}."
        )

    res_df.to_csv(cache_file, index=False)
    print(f"Klart: {len(res_df)} stationer sparade till {cache_file.name} ({skipped} överhoppade).", flush=True)
    return res_df


def main() -> None:
    cfg = prompt_parameter_choice()
    res_df = load_or_fetch_2025_data(cfg, use_cache=True, max_workers=8, max_stations=40)

    if cfg["mode"] == "temp":
        no_winter = res_df[res_df["right_val"] < 5].sort_values("right_val")
        print(f"\nStationer med < 5 sammanhängande minusdygn ({len(no_winter)} st):", flush=True)
        if not no_winter.empty:
            print(
                no_winter.rename(columns={"left_val": "minusdygn", "right_val": "max_svit"})[
                    ["namn", "minusdygn", "max_svit"]
                ].to_string(index=False),
                flush=True,
            )

    print("\nHämtar Sveriges gränser och beräknar heatmap...", flush=True)
    ne_url = "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip"
    world = gpd.read_file(ne_url)
    sweden_gdf = world[world["ADMIN"] == "Sweden"].to_crs("EPSG:3006")
    sweden_geom = sweden_gdf.geometry.union_all()

    stations_gdf = gpd.GeoDataFrame(
        res_df,
        geometry=gpd.points_from_xy(res_df["lon"], res_df["lat"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:3006")

    x_pts = stations_gdf.geometry.x.to_numpy()
    y_pts = stations_gdf.geometry.y.to_numpy()

    minx, miny, maxx, maxy = sweden_geom.bounds
    grid_x, grid_y = np.mgrid[minx:maxx:220j, miny:maxy:440j]
    inside_sweden = contains_xy(sweden_geom, grid_x, grid_y)

    def interpolate_masked(values: np.ndarray) -> np.ndarray:
        z_lin = griddata((x_pts, y_pts), values, (grid_x, grid_y), method="linear")
        z_near = griddata((x_pts, y_pts), values, (grid_x, grid_y), method="nearest")
        z = np.where(np.isnan(z_lin), z_near, z_lin)
        return np.where(inside_sweden, z, np.nan)

    z_left = interpolate_masked(stations_gdf["left_val"].to_numpy())
    z_right = interpolate_masked(stations_gdf["right_val"].to_numpy())

    # Blått = mindre värden, gult/ljust i mitten, rött = högre värden
    heatmap_cmap = "RdYlBu_r"

    fig, axes = plt.subplots(1, 2, figsize=(13, 10), constrained_layout=True)

    panels = [
        (axes[0], z_left, "left_val", cfg["left_title"], cfg["left_cbar"]),
        (axes[1], z_right, "right_val", cfg["right_title"], cfg["right_cbar"]),
    ]

    for ax, z_data, col_name, title, cbar_label in panels:
        mesh = ax.pcolormesh(grid_x, grid_y, z_data, cmap=heatmap_cmap, shading="auto")
        sweden_gdf.boundary.plot(ax=ax, color="#1f2937", linewidth=0.8)

        if cfg["mode"] == "temp" and col_name == "right_val":
            mild = stations_gdf[stations_gdf["right_val"] < 5]
            normal = stations_gdf[stations_gdf["right_val"] >= 5]
            ax.scatter(
                normal.geometry.x,
                normal.geometry.y,
                c=normal[col_name],
                cmap=heatmap_cmap,
                norm=mesh.norm,
                edgecolors="black",
                s=18,
                linewidth=0.4,
                zorder=3,
            )
            ax.scatter(
                mild.geometry.x,
                mild.geometry.y,
                facecolors="white",
                edgecolors="#111827",
                s=36,
                linewidth=1.2,
                zorder=4,
                label="< 5 dygn i följd (ingen vinter)",
            )
            ax.legend(loc="lower right", frameon=True, fontsize=9)
        else:
            ax.scatter(
                x_pts,
                y_pts,
                c=stations_gdf[col_name],
                cmap=heatmap_cmap,
                norm=mesh.norm,
                edgecolors="black",
                s=18,
                linewidth=0.4,
                zorder=3,
            )

        cbar = fig.colorbar(mesh, ax=ax, shrink=0.65, pad=0.02)
        cbar.set_label(cbar_label)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(f"Sverige 2025: {cfg['label']} (SMHI)", fontsize=15, fontweight="bold")
    out_img = BASE_DIR / f"sverige_2025_param_{cfg['param_id']}.png"
    plt.savefig(out_img, dpi=250)
    print(f"Sparade kartan till {out_img.resolve()}", flush=True)
    plt.show()


if __name__ == "__main__":
    main()