# ==============================================================================
# OFFLINE JUPYTER MAP APPLICATION (Bangladesh Demo)
# 100% Air-Gapped Ready:
#   - Interactive 3D Startup Globe (Plotly built-in offline Natural Earth map)
#   - Local OSM Tile Server + Flat-File Gazetteer (No database, no internet)
#   - Geodesic Distance + Compass Bearing + Live Cursor Coordinates
#   - Offline Report Inset Exporter (Stitches local tiles to PNG via Pillow)
#   - Measurement History Log & CSV Export
# Copy each "# %% CELL X" section into its own Jupyter Notebook cell and run.
# ==============================================================================

# %% CELL 1: Imports & Configuration
import math
import os
import threading
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output, Image as IPyImage
from ipyleaflet import Map, TileLayer, Marker, CircleMarker, Polyline
from geopy.distance import geodesic
from PIL import Image, ImageDraw, ImageFont

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Paths (relative to the notebook folder)
TILES_DIR = os.path.abspath("data/tiles")
GAZETTEER_PATH = os.path.abspath("data/BD.txt")
EXPORTS_DIR = os.path.abspath("exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)
TILE_SERVER_PORT = 8765

# Default map center: Dhaka, Bangladesh
DEFAULT_CENTER = (23.8103, 90.4125)
DEFAULT_ZOOM = 7

# Quick-jump hubs for the globe and toolbar
QUICK_HUBS = [
    ("Dhaka", 23.8103, 90.4125),
    ("Chattogram", 22.3569, 91.7832),
    ("Sylhet", 24.8949, 91.8687),
    ("Khulna", 22.8456, 89.5403),
    ("Cox's Bazar", 21.4272, 92.0058),
]


# %% CELL 2: Start Local Offline Tile Server (No Internet Required)
class QuietTileHandler(SimpleHTTPRequestHandler):
    """Serves local z/x/y.png tiles without spamming the notebook output."""
    def log_message(self, format, *args):
        pass

    def end_headers(self):
        # Allow browser to load tiles cleanly from localhost
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


def start_tile_server(directory, port=8765):
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"Warning: '{directory}' was empty. Place your z/x/y.png tiles there.")

    # Reuse existing server if cell is re-run
    if getattr(start_tile_server, "_running", False):
        print(f"Local tile server already running at http://127.0.0.1:{port}")
        return

    handler = partial(QuietTileHandler, directory=directory)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    start_tile_server._running = True
    print(f"Offline tile server started at http://127.0.0.1:{port}/{{z}}/{{x}}/{{y}}.png")


start_tile_server(TILES_DIR, TILE_SERVER_PORT)


# %% CELL 3: Load Gazetteer (Flat File - No Database Required)
def load_gazetteer(filepath):
    """
    Loads GeoNames tab-separated file (e.g., BD.txt).
    Falls back to a small built-in Bangladesh sample if BD.txt is not found yet.
    """
    if os.path.exists(filepath):
        # GeoNames standard columns: 1=name, 2=asciiname, 4=lat, 5=lon, 14=population
        df = pd.read_csv(
            filepath,
            sep="\t",
            header=None,
            usecols=[1, 2, 4, 5, 14],
            names=["name", "asciiname", "lat", "lon", "population"],
            dtype={"name": str, "asciiname": str, "lat": float, "lon": float},
            low_memory=False,
        )
        df["population"] = pd.to_numeric(df["population"], errors="coerce").fillna(0)
        df = df.sort_values(by="population", ascending=False).reset_index(drop=True)
        print(f"Loaded {len(df):,} places from {os.path.basename(filepath)}")
        return df
    else:
        print(f"'{filepath}' not found. Using built-in Bangladesh demo places.")
        return pd.DataFrame([
            {"name": "Dhaka", "asciiname": "Dhaka", "lat": 23.8103, "lon": 90.4125, "population": 10356500},
            {"name": "Chattogram", "asciiname": "Chattogram", "lat": 22.3569, "lon": 91.7832, "population": 3920222},
            {"name": "Khulna", "asciiname": "Khulna", "lat": 22.8456, "lon": 89.5403, "population": 1342339},
            {"name": "Rajshahi", "asciiname": "Rajshahi", "lat": 24.3745, "lon": 88.6042, "population": 700133},
            {"name": "Sylhet", "asciiname": "Sylhet", "lat": 24.8949, "lon": 91.8687, "population": 531663},
            {"name": "Cox's Bazar", "asciiname": "Cox's Bazar", "lat": 21.4272, "lon": 92.0058, "population": 253788},
            {"name": "Barishal", "asciiname": "Barishal", "lat": 22.7010, "lon": 90.3535, "population": 328278},
            {"name": "Rangpur", "asciiname": "Rangpur", "lat": 25.7439, "lon": 89.2752, "population": 343122},
        ])


gazetteer_df = load_gazetteer(GAZETTEER_PATH)


# %% CELL 4: Offline GIS Helpers (Bearing & Report Inset PNG Generator)
def calculate_bearing(p1, p2):
    """Returns initial compass bearing (0-360 deg) and cardinal direction from p1 to p2."""
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    bearing = (math.degrees(math.atan2(x, y)) + 360) % 360
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    cardinal = dirs[int((bearing + 22.5) // 45) % 8]
    return bearing, cardinal


def _latlon_to_world_px(lat, lon, zoom):
    """Convert geographic (lat, lon) to Web Mercator pixel coordinates at a given zoom."""
    lat = max(-85.0511, min(85.0511, lat))
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n * 256.0
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return x, y


def _get_font(size=14):
    """Loads a clean local font without requiring internet or external font files."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _available_tile_zooms(tiles_dir):
    if not os.path.isdir(tiles_dir):
        return []
    zooms = [int(d) for d in os.listdir(tiles_dir) if d.isdigit()]
    return sorted(zooms)


def export_report_inset_png(
    tiles_dir,
    exports_dir,
    title="Map Distance Inset",
    measure_points=None,
    search_point=None,
    fallback_center=DEFAULT_CENTER,
    fallback_zoom=DEFAULT_ZOOM,
):
    """
    Stitches local offline OSM tiles into a publication-ready PNG inset for reports.
    Draws geodesic measurement line, P1/P2 markers, North arrow, scale bar, and metadata bar.
    """
    measure_points = measure_points or []
    avail_zooms = _available_tile_zooms(tiles_dir)

    # Determine bounding box of interest
    focus_pts = list(measure_points)
    if search_point:
        focus_pts.append((search_point[0], search_point[1]))

    if len(focus_pts) >= 2:
        lats = [p[0] for p in focus_pts]
        lons = [p[1] for p in focus_pts]
        lat_pad = max((max(lats) - min(lats)) * 0.35, 0.25)
        lon_pad = max((max(lons) - min(lons)) * 0.35, 0.25)
        min_lat, max_lat = min(lats) - lat_pad, max(lats) + lat_pad
        min_lon, max_lon = min(lons) - lon_pad, max(lons) + lon_pad
    else:
        c_lat, c_lon = focus_pts[0] if focus_pts else fallback_center
        span = 1.2 if fallback_zoom <= 7 else 0.5
        min_lat, max_lat = c_lat - span, c_lat + span
        min_lon, max_lon = c_lon - span, c_lon + span

    # Pick the sharpest available local zoom that fits within a reasonable canvas
    chosen_zoom = fallback_zoom
    if avail_zooms:
        chosen_zoom = avail_zooms[0]
        for z in avail_zooms:
            x1, y2 = _latlon_to_world_px(min_lat, min_lon, z)
            x2, y1 = _latlon_to_world_px(max_lat, max_lon, z)
            if abs(x2 - x1) <= 1280 and abs(y2 - y1) <= 900:
                chosen_zoom = z

    # Compute pixel & tile bounds
    px_min_x, px_max_y = _latlon_to_world_px(min_lat, min_lon, chosen_zoom)
    px_max_x, px_min_y = _latlon_to_world_px(max_lat, max_lon, chosen_zoom)

    # Ensure a minimum crisp output size (900 x 560)
    map_w = max(int(px_max_x - px_min_x), 900)
    map_h = max(int(px_max_y - px_min_y), 560)
    cx = (px_min_x + px_max_x) / 2.0
    cy = (px_min_y + px_max_y) / 2.0
    origin_x = cx - map_w / 2.0
    origin_y = cy - map_h / 2.0

    tx_min = int(math.floor(origin_x / 256.0))
    tx_max = int(math.floor((origin_x + map_w) / 256.0))
    ty_min = int(math.floor(origin_y / 256.0))
    ty_max = int(math.floor((origin_y + map_h) / 256.0))

    header_h = 54
    footer_h = 68
    canvas = Image.new("RGB", (map_w, map_h + header_h + footer_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    # 1. Stitch local OSM tiles (or draw a neat fallback grid if a tile is missing)
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            paste_x = int(tx * 256 - origin_x)
            paste_y = int(ty * 256 - origin_y) + header_h
            tile_path = os.path.join(tiles_dir, str(chosen_zoom), str(tx), f"{ty}.png")
            if os.path.exists(tile_path):
                try:
                    with Image.open(tile_path) as tile_img:
                        canvas.paste(tile_img.convert("RGB"), (paste_x, paste_y))
                except Exception:
                    pass
            else:
                draw.rectangle(
                    [paste_x, paste_y, paste_x + 255, paste_y + 255],
                    fill=(232, 238, 245),
                    outline=(210, 220, 232),
                )

    def to_canvas_xy(lat, lon):
        wx, wy = _latlon_to_world_px(lat, lon, chosen_zoom)
        return (wx - origin_x, (wy - origin_y) + header_h)

    # 2. Draw search marker (if present)
    if search_point:
        sx, sy = to_canvas_xy(search_point[0], search_point[1])
        draw.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=(37, 99, 235), outline=(255, 255, 255), width=2)
        draw.text((sx + 12, sy - 8), str(search_point[2]), fill=(15, 23, 42), font=_get_font(13))

    # 3. Draw measurement line & points
    summary_text = "Area Snapshot (No active 2-point measurement)"
    if len(measure_points) == 2:
        p1, p2 = measure_points
        c1 = to_canvas_xy(p1[0], p1[1])
        c2 = to_canvas_xy(p2[0], p2[1])
        # Subtle white casing + crisp crimson line
        draw.line([c1, c2], fill=(255, 255, 255), width=6)
        draw.line([c1, c2], fill=(220, 38, 38), width=3)

        dist = geodesic(p1, p2)
        bearing, cardinal = calculate_bearing(p1, p2)
        summary_text = (
            f"Distance: {dist.kilometers:.2f} km ({dist.miles:.2f} mi)   |   "
            f"Bearing: {bearing:.1f} deg ({cardinal})   |   "
            f"P1: {p1[0]:.4f}, {p1[1]:.4f}  ->  P2: {p2[0]:.4f}, {p2[1]:.4f}"
        )

        # Midpoint distance badge on the map
        mx, my = (c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0
        badge = f"{dist.kilometers:.2f} km"
        draw.rounded_rectangle([mx - 44, my - 14, mx + 44, my + 12], radius=6, fill=(15, 23, 42), outline=(255, 255, 255), width=1)
        draw.text((mx - 34, my - 9), badge, fill=(255, 255, 255), font=_get_font(13))

    for idx, pt in enumerate(measure_points, start=1):
        px, py = to_canvas_xy(pt[0], pt[1])
        fill_col = (13, 148, 136) if idx == 1 else (220, 38, 38)
        draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=fill_col, outline=(255, 255, 255), width=3)
        draw.text((px + 13, py - 8), f"P{idx}", fill=(15, 23, 42), font=_get_font(14))

    # 4. Draw North Arrow (Top-Right of map area)
    nx, ny = map_w - 42, header_h + 44
    draw.ellipse([nx - 22, ny - 22, nx + 22, ny + 22], fill=(255, 255, 255), outline=(30, 41, 59), width=2)
    draw.polygon([(nx, ny - 14), (nx - 7, ny + 6), (nx, ny + 1), (nx + 7, ny + 6)], fill=(15, 23, 42))
    draw.text((nx - 4, ny + 7), "N", fill=(15, 23, 42), font=_get_font(11))

    # 5. Draw Metric Scale Bar (Bottom-Left of map area)
    mid_lat = (min_lat + max_lat) / 2.0
    meters_per_px = 156543.03392 * math.cos(math.radians(mid_lat)) / (2.0 ** chosen_zoom)
    target_m = meters_per_px * 120
    nice_steps = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000]
    bar_m = min(nice_steps, key=lambda s: abs(s - target_m))
    bar_px = max(40, int(bar_m / meters_per_px))
    bar_label = f"{bar_m // 1000} km" if bar_m >= 1000 else f"{bar_m} m"

    sx0, sy0 = 24, header_h + map_h - 32
    draw.rounded_rectangle([sx0 - 10, sy0 - 16, sx0 + bar_px + 20, sy0 + 18], radius=6, fill=(255, 255, 255), outline=(148, 163, 184))
    draw.rectangle([sx0, sy0 + 2, sx0 + bar_px, sy0 + 8], fill=(15, 23, 42))
    draw.text((sx0, sy0 - 13), f"Scale: {bar_label}  (Zoom {chosen_zoom})", fill=(15, 23, 42), font=_get_font(12))

    # 6. Draw Clean Report Header & Footer Bars
    draw.rectangle([0, 0, map_w, header_h], fill=(15, 23, 42))
    draw.text((20, 15), title or "Offline Map Report Inset", fill=(255, 255, 255), font=_get_font(20))
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    draw.text((map_w - 175, 19), f"Offline GIS | {ts}", fill=(148, 163, 184), font=_get_font(12))

    footer_y = header_h + map_h
    draw.rectangle([0, footer_y, map_w, footer_y + footer_h], fill=(248, 250, 252))
    draw.line([(0, footer_y), (map_w, footer_y)], fill=(203, 213, 225), width=2)
    draw.text((20, footer_y + 14), summary_text, fill=(15, 23, 42), font=_get_font(14))
    draw.text((20, footer_y + 39), "Source: Offline OpenStreetMap Tiles & Local Gazetteer (WGS-84 Geodesic)", fill=(100, 116, 139), font=_get_font(12))

    filename = f"map_inset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    out_path = os.path.join(exports_dir, filename)
    canvas.save(out_path, format="PNG")
    return out_path


# %% CELL 5: Build Interactive Startup Globe + Main Offline Map Dashboard
# Custom lightweight CSS for a clean, modern look (100% local, no external fonts)
app_css = widgets.HTML("""
<style>
.ogis-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 14px 20px;
    border-radius: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.ogis-badge {
    background: #10b981;
    color: #052e16;
    font-weight: 700;
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 999px;
    letter-spacing: 0.4px;
}
.ogis-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}
.ogis-hero {
    background: linear-gradient(135deg, #0b1120 0%, #172554 100%);
    color: #f8fafc;
    padding: 22px 26px;
    border-radius: 14px;
    margin-bottom: 12px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
</style>
""")

# ==============================================================================
# VIEW 1: INTERACTIVE 3D STARTUP GLOBE (100% OFFLINE)
# ==============================================================================
globe_hero = widgets.HTML("""
<div class="ogis-hero">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <div>
            <div style="font-size:22px; font-weight:700; letter-spacing:-0.3px;">
                Offline GeoExplorer — Interactive Global Overview
            </div>
            <div style="font-size:13px; color:#cbd5e1; margin-top:4px;">
                Drag to rotate the 3D globe • Scroll to zoom • Demo Region: <b>Bangladesh</b>
            </div>
        </div>
        <span class="ogis-badge">100% AIR-GAPPED OFFLINE</span>
    </div>
</div>
""")

globe_out = widgets.Output(layout=widgets.Layout(width="100%"))


def render_offline_globe():
    with globe_out:
        clear_output(wait=True)
        if not PLOTLY_AVAILABLE:
            display(widgets.HTML(
                "<div class='ogis-card'><b>Note:</b> Install <code>plotly</code> from your offline wheelhouse to enable the interactive 3D globe.</div>"
            ))
            return

        hub_names = [h[0] for h in QUICK_HUBS]
        hub_lats = [h[1] for h in QUICK_HUBS]
        hub_lons = [h[2] for h in QUICK_HUBS]

        fig = go.Figure()

        # Highlight Bangladesh hubs on the 3D orthographic globe (uses Plotly's built-in offline map data)
        fig.add_trace(go.Scattergeo(
            lat=hub_lats,
            lon=hub_lons,
            text=[f"<b>{n}</b><br>{la:.3f}, {lo:.3f}" for n, la, lo in QUICK_HUBS],
            hoverinfo="text",
            mode="markers+text",
            textposition="top right",
            textfont=dict(color="#f8fafc", size=11),
            marker=dict(
                size=[13, 9, 9, 9, 9],
                color=["#f43f5e", "#38bdf8", "#38bdf8", "#38bdf8", "#38bdf8"],
                line=dict(width=1.5, color="#ffffff"),
            ),
            name="Bangladesh Hubs",
        ))

        fig.update_geos(
            projection_type="orthographic",
            projection_rotation=dict(lon=90.4, lat=23.8, roll=0),
            showland=True,
            landcolor="#1e293b",
            showocean=True,
            oceancolor="#0f172a",
            showcountries=True,
            countrycolor="#475569",
            showcoastlines=True,
            coastlinecolor="#38bdf8",
            showlakes=True,
            lakecolor="#0f172a",
            lataxis_showgrid=True,
            lonaxis_showgrid=True,
            lataxis_gridcolor="rgba(148, 163, 184, 0.18)",
            lonaxis_gridcolor="rgba(148, 163, 184, 0.18)",
            bgcolor="#0b1120",
        )

        fig.update_layout(
            height=460,
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="#0b1120",
            showlegend=False,
        )
        fig.show()


enter_workspace_btn = widgets.Button(
    description="Launch Offline Map Workspace  →",
    button_style="success",
    layout=widgets.Layout(width="280px", height="42px"),
)

startup_screen = widgets.VBox(
    [
        globe_hero,
        globe_out,
        widgets.HBox([enter_workspace_btn], layout=widgets.Layout(justify_content="center", margin="10px 0 0 0")),
    ],
    layout=widgets.Layout(width="100%"),
)

# ==============================================================================
# VIEW 2: MAIN WORKING MAP SCREEN
# ==============================================================================
offline_osm_layer = TileLayer(
    url=f"http://127.0.0.1:{TILE_SERVER_PORT}/{{z}}/{{x}}/{{y}}.png",
    attribution="Offline OpenStreetMap",
    min_zoom=4,
    max_zoom=18,
    name="Offline OSM",
)

m = Map(
    center=DEFAULT_CENTER,
    zoom=DEFAULT_ZOOM,
    layers=(offline_osm_layer,),
    scroll_wheel_zoom=True,
    layout=widgets.Layout(width="100%", height="500px"),
)

state = {
    "search_marker": None,
    "search_point": None,   # (lat, lon, title)
    "measure_points": [],   # Up to 2 (lat, lon) tuples
    "measure_markers": [],
    "distance_line": None,
    "history": [],          # Saved measurement records
}

# --- Header & Controls ---
back_to_globe_btn = widgets.Button(
    description="🌐 3D Globe",
    button_style="",
    layout=widgets.Layout(width="115px"),
)
workspace_header = widgets.HBox(
    [
        widgets.HTML(
            "<div class='ogis-header' style='width:100%;'>"
            "<div><b style='font-size:16px;'>Offline Map Workspace</b> "
            "<span style='color:#94a3b8; font-size:12px;'>| Bangladesh OSM + Gazetteer</span></div>"
            "<span class='ogis-badge'>OFFLINE MODE</span>"
            "</div>",
            layout=widgets.Layout(flex="1"),
        ),
        back_to_globe_btn,
    ],
    layout=widgets.Layout(align_items="center", gap="10px"),
)

search_input = widgets.Text(
    placeholder="Place name (e.g., Sylhet) or coordinates (e.g., 23.81, 90.41)",
    description="Search:",
    layout=widgets.Layout(width="420px"),
)
search_btn = widgets.Button(description="Locate", button_style="primary", layout=widgets.Layout(width="90px"))
results_dropdown = widgets.Dropdown(
    options=[],
    description="Matches:",
    layout=widgets.Layout(width="420px", display="none"),
)

measure_toggle = widgets.ToggleButton(
    value=False,
    description="Measure Distance (2 Points)",
    button_style="info",
    layout=widgets.Layout(width="215px"),
)
clear_btn = widgets.Button(description="Clear Map", button_style="warning", layout=widgets.Layout(width="100px"))

inset_title_input = widgets.Text(
    value="Bangladesh Distance Analysis",
    description="Inset Title:",
    layout=widgets.Layout(width="300px"),
)
export_inset_btn = widgets.Button(
    description="Save Report Inset (PNG)",
    button_style="success",
    layout=widgets.Layout(width="195px"),
)
save_log_btn = widgets.Button(
    description="Export Log (CSV)",
    button_style="",
    layout=widgets.Layout(width="140px"),
)

cursor_label = widgets.HTML(
    value="<span style='color:#475569; font-size:12px;'><b>Cursor:</b> Move mouse over map...</span>"
)
status_label = widgets.HTML(
    value="<div class='ogis-card'><b>Status:</b> Ready. Search a place/coordinate or enable <b>Measure Distance</b>.</div>"
)
history_html = widgets.HTML(value="")
inset_preview_out = widgets.Output()


# --- Workspace Helper Functions ---
def show_search_marker(lat, lon, title):
    if state["search_marker"] in m.layers:
        m.remove(state["search_marker"])
    marker = Marker(location=(lat, lon), draggable=False, title=title)
    state["search_marker"] = marker
    state["search_point"] = (lat, lon, title)
    m.add(marker)
    m.center = (lat, lon)
    m.zoom = max(m.zoom, 9)


def clear_measurement_layers():
    for mk in state["measure_markers"]:
        if mk in m.layers:
            m.remove(mk)
    if state["distance_line"] in m.layers:
        m.remove(state["distance_line"])
    state["measure_points"] = []
    state["measure_markers"] = []
    state["distance_line"] = None


def refresh_history_table():
    if not state["history"]:
        history_html.value = ""
        return
    rows = "".join(
        f"<tr>"
        f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0;'>{i}</td>"
        f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0;'>{r['time']}</td>"
        f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0;'><code>{r['p1']}</code> → <code>{r['p2']}</code></td>"
        f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0;'><b>{r['km']:.2f} km</b> ({r['mi']:.2f} mi)</td>"
        f"<td style='padding:4px 8px; border-bottom:1px solid #e2e8f0;'>{r['bearing']}</td>"
        f"</tr>"
        for i, r in enumerate(state["history"][-5:], start=1)
    )
    history_html.value = (
        "<div class='ogis-card'>"
        "<b>Recent Measurements (Last 5):</b>"
        "<table style='width:100%; border-collapse:collapse; font-size:12px; margin-top:6px;'>"
        "<tr style='background:#e2e8f0; text-align:left;'>"
        "<th style='padding:4px 8px;'>#</th><th style='padding:4px 8px;'>Time</th>"
        "<th style='padding:4px 8px;'>Points</th><th style='padding:4px 8px;'>Distance</th>"
        "<th style='padding:4px 8px;'>Bearing</th></tr>"
        f"{rows}</table></div>"
    )


# Quick-jump buttons for major Bangladesh hubs
quick_buttons = []
for hub_name, h_lat, h_lon in QUICK_HUBS:
    btn = widgets.Button(description=hub_name, layout=widgets.Layout(width="auto", height="28px"))
    btn.on_click(lambda _, n=hub_name, la=h_lat, lo=h_lon: (
        show_search_marker(la, lo, n),
        setattr(status_label, "value", f"<div class='ogis-card'><b>Status:</b> Jumped to <b>{n}</b> (<code>{la:.4f}, {lo:.4f}</code>).</div>"),
    ))
    quick_buttons.append(btn)


# --- Event Handlers ---
def on_search_clicked(_=None):
    query = search_input.value.strip()
    if not query:
        return

    parts = query.replace(" ", "").split(",")
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                results_dropdown.layout.display = "none"
                show_search_marker(lat, lon, f"({lat:.4f}, {lon:.4f})")
                status_label.value = (
                    f"<div class='ogis-card'><b>Status:</b> Moved to coordinates <code>{lat:.5f}, {lon:.5f}</code>.</div>"
                )
                return
        except ValueError:
            pass

    mask = (
        gazetteer_df["name"].str.contains(query, case=False, na=False)
        | gazetteer_df["asciiname"].str.contains(query, case=False, na=False)
    )
    matches = gazetteer_df[mask].head(20)

    if matches.empty:
        results_dropdown.layout.display = "none"
        status_label.value = f"<div class='ogis-card'><b>Status:</b> No place found matching '<i>{query}</i>'.</div>"
        return

    options = [
        (f"{row['name']} ({row['lat']:.4f}, {row['lon']:.4f})", (row["lat"], row["lon"], row["name"]))
        for _, row in matches.iterrows()
    ]
    results_dropdown.options = options
    results_dropdown.layout.display = "flex"

    lat, lon, name = options[0][1]
    show_search_marker(lat, lon, name)
    status_label.value = (
        f"<div class='ogis-card'><b>Status:</b> Found {len(options)} match(es). Showing <b>{name}</b> "
        f"(<code>{lat:.4f}, {lon:.4f}</code>).</div>"
    )


def on_dropdown_change(change):
    if change["type"] == "change" and change["name"] == "value" and change["new"]:
        lat, lon, name = change["new"]
        show_search_marker(lat, lon, name)
        status_label.value = (
            f"<div class='ogis-card'><b>Status:</b> Selected <b>{name}</b> (<code>{lat:.4f}, {lon:.4f}</code>).</div>"
        )


def on_map_interaction(**kwargs):
    event_type = kwargs.get("type")
    coords = kwargs.get("coordinates")

    # Live cursor coordinates on hover
    if event_type == "mousemove" and coords:
        cursor_label.value = (
            f"<span style='color:#475569; font-size:12px;'>"
            f"<b>Cursor:</b> Lat <code>{coords[0]:.5f}</code>, Lon <code>{coords[1]:.5f}</code> | "
            f"<b>Zoom:</b> {int(m.zoom)}</span>"
        )
        return

    if event_type != "click" or not measure_toggle.value or not coords:
        return

    lat, lon = coords
    if len(state["measure_points"]) >= 2:
        clear_measurement_layers()

    state["measure_points"].append((lat, lon))
    point_num = len(state["measure_points"])
    color = "#0d9488" if point_num == 1 else "#dc2626"

    marker = CircleMarker(
        location=(lat, lon),
        radius=8,
        color=color,
        fill_color=color,
        fill_opacity=0.88,
    )
    state["measure_markers"].append(marker)
    m.add(marker)

    if point_num == 1:
        status_label.value = (
            f"<div class='ogis-card'><b>Measure Mode:</b> Point 1 (teal) marked at <code>{lat:.5f}, {lon:.5f}</code>. "
            "Click a second point on the map.</div>"
        )
    elif point_num == 2:
        p1, p2 = state["measure_points"]
        line = Polyline(locations=[p1, p2], color="#dc2626", weight=3, fill=False)
        state["distance_line"] = line
        m.add(line)

        dist = geodesic(p1, p2)
        bearing, cardinal = calculate_bearing(p1, p2)

        state["history"].append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "p1": f"{p1[0]:.4f}, {p1[1]:.4f}",
            "p2": f"{p2[0]:.4f}, {p2[1]:.4f}",
            "km": dist.kilometers,
            "meters": dist.meters,
            "mi": dist.miles,
            "bearing": f"{bearing:.1f}° ({cardinal})",
        })
        refresh_history_table()

        status_label.value = (
            f"<div class='ogis-card'>"
            f"<b>Distance:</b> <span style='color:#dc2626; font-size:15px;'><b>{dist.kilometers:.2f} km</b></span> "
            f"({dist.meters:,.0f} m / {dist.miles:.2f} mi) &nbsp;|&nbsp; "
            f"<b>Bearing:</b> <b>{bearing:.1f}° {cardinal}</b><br>"
            f"<span style='font-size:12px; color:#475569;'>P1: <code>{p1[0]:.4f}, {p1[1]:.4f}</code> → "
            f"P2: <code>{p2[0]:.4f}, {p2[1]:.4f}</code></span>"
            f"</div>"
        )


def on_clear_clicked(_):
    clear_measurement_layers()
    if state["search_marker"] in m.layers:
        m.remove(state["search_marker"])
        state["search_marker"] = None
        state["search_point"] = None
    results_dropdown.layout.display = "none"
    with inset_preview_out:
        clear_output()
    status_label.value = "<div class='ogis-card'><b>Status:</b> Map markers cleared.</div>"


def on_export_inset_clicked(_):
    try:
        out_path = export_report_inset_png(
            tiles_dir=TILES_DIR,
            exports_dir=EXPORTS_DIR,
            title=inset_title_input.value.strip() or "Offline Map Report Inset",
            measure_points=state["measure_points"],
            search_point=state["search_point"],
            fallback_center=tuple(m.center),
            fallback_zoom=int(m.zoom),
        )
        rel_path = os.path.relpath(out_path)
        status_label.value = (
            f"<div class='ogis-card'><b>Report Inset Saved:</b> <code>{rel_path}</code> "
            "(Ready to insert into Word / PowerPoint / LaTeX reports!)</div>"
        )
        with inset_preview_out:
            clear_output(wait=True)
            display(widgets.HTML(f"<b>Saved Report Inset Preview (<code>{rel_path}</code>):</b>"))
            display(IPyImage(filename=out_path, width=680))
    except Exception as e:
        status_label.value = f"<div class='ogis-card' style='color:#b91c1c;'><b>Export Error:</b> {e}</div>"


def on_save_log_clicked(_):
    if not state["history"]:
        status_label.value = "<div class='ogis-card'><b>Status:</b> No measurements in history to export yet.</div>"
        return
    csv_path = os.path.join(EXPORTS_DIR, f"measurements_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    pd.DataFrame(state["history"]).to_csv(csv_path, index=False)
    status_label.value = f"<div class='ogis-card'><b>CSV Exported:</b> <code>{os.path.relpath(csv_path)}</code></div>"


# Wire up Workspace events
search_btn.on_click(on_search_clicked)
results_dropdown.observe(on_dropdown_change)
clear_btn.on_click(on_clear_clicked)
export_inset_btn.on_click(on_export_inset_clicked)
save_log_btn.on_click(on_save_log_clicked)
m.on_interaction(on_map_interaction)

workspace_screen = widgets.VBox(
    [
        workspace_header,
        widgets.HBox([search_input, search_btn, measure_toggle, clear_btn], layout=widgets.Layout(flex_flow="row wrap", gap="6px")),
        results_dropdown,
        widgets.HBox(
            [widgets.HTML("<b style='font-size:12px; color:#475569; margin-right:6px;'>Quick Jump:</b>")] + quick_buttons,
            layout=widgets.Layout(align_items="center", gap="4px", margin="4px 0"),
        ),
        status_label,
        m,
        widgets.HBox([cursor_label], layout=widgets.Layout(justify_content="space-between", margin="4px 0 8px 0")),
        widgets.HBox(
            [inset_title_input, export_inset_btn, save_log_btn],
            layout=widgets.Layout(align_items="center", gap="8px", flex_flow="row wrap"),
        ),
        history_html,
        inset_preview_out,
    ],
    layout=widgets.Layout(width="100%", display="none"),
)


# ==============================================================================
# VIEW SWITCHING (Startup Globe <-> Main Map Workspace)
# ==============================================================================
def switch_to_workspace(_=None):
    startup_screen.layout.display = "none"
    workspace_screen.layout.display = "flex"


def switch_to_globe(_=None):
    workspace_screen.layout.display = "none"
    startup_screen.layout.display = "flex"


enter_workspace_btn.on_click(switch_to_workspace)
back_to_globe_btn.on_click(switch_to_globe)

# Render the offline 3D globe and display the complete app
render_offline_globe()
display(app_css, startup_screen, workspace_screen)