# ==============================================================================
# OFFLINE JUPYTER MAP APPLICATION (Bangladesh Demo)
# 100% Air-Gapped Ready (No CDN icons, no online basemaps, no database)
# Copy each "# %% CELL X" section into its own Jupyter Notebook cell and run.
# ==============================================================================

# %% CELL 1: Imports & Configuration
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import ipywidgets as widgets
from IPython.display import display
from ipyleaflet import Map, TileLayer, Marker, CircleMarker, Polyline
from geopy.distance import geodesic

# Paths (relative to the notebook folder)
TILES_DIR = os.path.abspath("data/tiles")
GAZETTEER_PATH = os.path.abspath("data/BD.txt")
TILE_SERVER_PORT = 8765

# Default map center: Dhaka, Bangladesh
DEFAULT_CENTER = (23.8103, 90.4125)
DEFAULT_ZOOM = 7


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


# %% CELL 4: Build & Display the Interactive Offline Map Application
# 1. Create offline TileLayer pointing to our local Python HTTP server
offline_osm_layer = TileLayer(
    url=f"http://127.0.0.1:{TILE_SERVER_PORT}/{{z}}/{{x}}/{{y}}.png",
    attribution="Offline OpenStreetMap",
    min_zoom=4,
    max_zoom=18,
    name="Offline OSM",
)

# Pass layers=(offline_osm_layer,) so ipyleaflet NEVER tries to load the online default map
m = Map(
    center=DEFAULT_CENTER,
    zoom=DEFAULT_ZOOM,
    layers=(offline_osm_layer,),
    scroll_wheel_zoom=True,
    layout=widgets.Layout(width="100%", height="520px"),
)

# State trackers for map overlays
state = {
    "search_marker": None,
    "measure_points": [],   # Stores up to 2 (lat, lon) tuples
    "measure_markers": [],
    "distance_line": None,
}

# --- UI Widgets (No external icon fonts required) ---
search_input = widgets.Text(
    placeholder="Enter place name (e.g., Sylhet) or coordinates (e.g., 23.81, 90.41)",
    description="Search:",
    layout=widgets.Layout(width="420px"),
)
search_btn = widgets.Button(description="Go", button_style="primary")
results_dropdown = widgets.Dropdown(
    options=[],
    description="Matches:",
    layout=widgets.Layout(width="420px", display="none"),
)

measure_toggle = widgets.ToggleButton(
    value=False,
    description="Measure Distance (Click 2 Points)",
    button_style="info",
    layout=widgets.Layout(width="260px"),
)
clear_btn = widgets.Button(
    description="Clear Markers",
    button_style="warning",
)
status_label = widgets.HTML(
    value="<b>Status:</b> Ready. Search a place/coordinate or click 'Measure Distance'."
)


# --- Helper Functions ---
def show_search_marker(lat, lon, title):
    if state["search_marker"] in m.layers:
        m.remove(state["search_marker"])
    # Standard Marker uses Leaflet's locally bundled marker image (100% offline)
    marker = Marker(location=(lat, lon), draggable=False, title=title)
    state["search_marker"] = marker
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


# --- Event Handlers ---
def on_search_clicked(_=None):
    query = search_input.value.strip()
    if not query:
        return

    # 1. Check if input is "lat, lon" coordinates
    parts = query.replace(" ", "").split(",")
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                results_dropdown.layout.display = "none"
                show_search_marker(lat, lon, f"Coordinate ({lat:.4f}, {lon:.4f})")
                status_label.value = (
                    f"<b>Status:</b> Moved to coordinates <code>{lat:.5f}, {lon:.5f}</code>."
                )
                return
        except ValueError:
            pass  # Not coordinates; fall through to place name search

    # 2. Search Gazetteer by place name (case-insensitive substring match)
    mask = (
        gazetteer_df["name"].str.contains(query, case=False, na=False)
        | gazetteer_df["asciiname"].str.contains(query, case=False, na=False)
    )
    matches = gazetteer_df[mask].head(20)

    if matches.empty:
        results_dropdown.layout.display = "none"
        status_label.value = f"<b>Status:</b> No place found matching '<i>{query}</i>'."
        return

    options = [
        (f"{row['name']} ({row['lat']:.4f}, {row['lon']:.4f})", (row["lat"], row["lon"], row["name"]))
        for _, row in matches.iterrows()
    ]
    results_dropdown.options = options
    results_dropdown.layout.display = "flex"

    # Immediately jump to top match
    lat, lon, name = options[0][1]
    show_search_marker(lat, lon, name)
    status_label.value = (
        f"<b>Status:</b> Found {len(options)} match(es). Showing <b>{name}</b> "
        f"(<code>{lat:.4f}, {lon:.4f}</code>)."
    )


def on_dropdown_change(change):
    if change["type"] == "change" and change["name"] == "value" and change["new"]:
        lat, lon, name = change["new"]
        show_search_marker(lat, lon, name)
        status_label.value = f"<b>Status:</b> Selected <b>{name}</b> (<code>{lat:.4f}, {lon:.4f}</code>)."


def on_map_interaction(**kwargs):
    if kwargs.get("type") != "click" or not measure_toggle.value:
        return

    lat, lon = kwargs.get("coordinates")

    # If 2 points already exist, start a fresh measurement
    if len(state["measure_points"]) >= 2:
        clear_measurement_layers()

    state["measure_points"].append((lat, lon))
    point_num = len(state["measure_points"])
    color = "#2a9d8f" if point_num == 1 else "#e63946"

    # CircleMarker is pure local SVG/Canvas (zero external icon/font dependencies)
    marker = CircleMarker(
        location=(lat, lon),
        radius=8,
        color=color,
        fill_color=color,
        fill_opacity=0.85,
    )
    state["measure_markers"].append(marker)
    m.add(marker)

    if point_num == 1:
        status_label.value = (
            f"<b>Measure Mode:</b> Point 1 (green) marked at <code>{lat:.5f}, {lon:.5f}</code>. "
            "Click a second point on the map."
        )
    elif point_num == 2:
        p1, p2 = state["measure_points"]
        line = Polyline(locations=[p1, p2], color="#e63946", weight=3, fill=False)
        state["distance_line"] = line
        m.add(line)

        dist = geodesic(p1, p2)
        status_label.value = (
            f"<b>Distance:</b> <span style='color:#d62828; font-size:14px;'>"
            f"<b>{dist.kilometers:.2f} km</b> ({dist.meters:,.0f} m / {dist.miles:.2f} mi)</span> "
            f"| P1: <code>{p1[0]:.4f}, {p1[1]:.4f}</code> → P2: <code>{p2[0]:.4f}, {p2[1]:.4f}</code>"
        )


def on_clear_clicked(_):
    clear_measurement_layers()
    if state["search_marker"] in m.layers:
        m.remove(state["search_marker"])
        state["search_marker"] = None
    results_dropdown.layout.display = "none"
    status_label.value = "<b>Status:</b> All markers cleared."


# Wire up events (compatible with ipywidgets 8+)
search_btn.on_click(on_search_clicked)
results_dropdown.observe(on_dropdown_change)
clear_btn.on_click(on_clear_clicked)
m.on_interaction(on_map_interaction)

# Layout and Display
controls = widgets.VBox([
    widgets.HBox([search_input, search_btn]),
    results_dropdown,
    widgets.HBox([measure_toggle, clear_btn]),
    status_label,
])

display(controls, m)