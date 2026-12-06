import asyncio
import math
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response

SECTORS = {
    "VABB": {
        "name": "MUMBAI CSMIA",
        "icao": "VABB",
        "lat": 19.0896,
        "lon": 72.8656,
        "elev_ft": 39,
        "runways": [
            {"label": "09/27", "ends": [("09", 89), ("27", 269)], "hdg": 89, "len_nm": 10},
            {"label": "14/32", "ends": [("14", 140), ("32", 320)], "hdg": 140, "len_nm": 8},
        ],
    },
    "VAPO": {
        "name": "PUNE LOHEGAON",
        "icao": "VAPO",
        "lat": 18.5821,
        "lon": 73.9197,
        "elev_ft": 1940,
        "runways": [
            {"label": "10/28", "ends": [("10", 94), ("28", 274)], "hdg": 94, "len_nm": 10},
        ],
    },
}

CATEGORY_MAP = {
    "A1": "LIGHT",
    "A2": "SMALL",
    "A3": "LARGE",
    "A4": "HVY VORTEX",
    "A5": "HEAVY",
    "A6": "HIGH PERF",
    "A7": "ROTORCRAFT",
}

RADIUS_NM = 250
POLL_INTERVAL_SEC = 12
IDLE_TIMEOUT_SEC = 60
OPENSKY_TTL_SEC = 30
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

state = {
    "sector": "VABB",
    "sector_info": SECTORS["VABB"],
    "updated_at": 0,
    "source": "INIT",
    "aircraft": [],
    "stats": {},
    "metar": None,
    "taf": None,
    "runway_ops": [],
    "sigmets": [],
    "error": None,
}
trails: dict[str, deque] = {}
intel_cache: dict[str, dict] = {}
wx_cache: dict[str, tuple[float, object]] = {}
opensky_cache: dict[str, tuple[float, list[dict]]] = {}

last_client_ping = time.time()
wake_event = asyncio.Event()
wake_event.set()


def touch_activity():
    global last_client_ping
    last_client_ping = time.time()
    wake_event.set()


def haversine_nm_and_bearing(lat1, lon1, lat2, lon2):
    r_nm = 3440.065
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    dist_nm = 2 * r_nm * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    bearing = (math.degrees(math.atan2(y, x)) + 360) % 360
    return round(dist_nm, 2), round(bearing, 1)


def elevation_angle_deg(dist_nm, alt_ft, elev_ft):
    if not isinstance(alt_ft, (int, float)) or dist_nm <= 0:
        return 0.0
    rel_alt_ft = max(0, alt_ft - elev_ft)
    return round(math.degrees(math.atan2(rel_alt_ft, dist_nm * 6076.12)), 1)


def classify_phase(alt, vrate, dist_nm):
    if alt == "ground" or (isinstance(alt, (int, float)) and alt < 300):
        return "GND"
    if isinstance(alt, (int, float)) and alt < 4500 and vrate < -250 and dist_nm < 15:
        return "FINAL"
    if vrate > 350:
        return "CLIMB"
    if vrate < -350:
        return "DESC"
    return "CRUISE"


def calc_ils_glideslope(phase, alt_num, elev_ft, dist_nm):
    if phase != "FINAL" or alt_num <= elev_ft or dist_nm <= 0.3:
        return None
    actual_agl = alt_num - elev_ft
    expected_agl = dist_nm * 318.4
    diff = round(actual_agl - expected_agl)
    if abs(diff) <= 250:
        return f"ON GS ({diff:+d} ft)"
    return f"HIGH (+{diff} ft)" if diff > 0 else f"LOW ({diff} ft)"


def calc_runway_ops(sec, metar):
    if not metar or metar.get("wspd") is None or not isinstance(metar.get("wdir"), (int, float)):
        return []
    wdir, wspd = metar["wdir"], metar["wspd"]
    ops = []
    for rwy in sec["runways"]:
        best = None
        for end_name, hdg in rwy["ends"]:
            angle = math.radians(wdir - hdg)
            hw = round(wspd * math.cos(angle), 1)
            xw = round(abs(wspd * math.sin(angle)), 1)
            side = "R" if math.sin(angle) >= 0 else "L"
            cand = {"rwy": f"RWY {end_name}", "hw": hw, "xw": xw, "xside": side}
            if best is None or cand["hw"] > best["hw"]:
                best = cand
        if best:
            ops.append(best)
    ops.sort(key=lambda x: x["hw"], reverse=True)
    return ops


def compute_sector_stats(aircraft):
    if not aircraft:
        return {}
    arrivals = sum(1 for a in aircraft if a["phase"] in {"FINAL", "DESC"})
    departures = sum(1 for a in aircraft if a["phase"] == "CLIMB")
    cruise = sum(1 for a in aircraft if a["phase"] == "CRUISE")
    prefixes = [a["callsign"][:3] for a in aircraft if len(a["callsign"]) >= 4 and a["callsign"][:3].isalpha()]
    top_airlines = [{"code": k, "count": v} for k, v in Counter(prefixes).most_common(4)]
    airborne = [a for a in aircraft if isinstance(a["alt"], (int, float)) and a["alt"] > 0]
    highest = max(airborne, key=lambda x: x["alt"]) if airborne else None
    fastest = max(airborne, key=lambda x: x["gs"]) if airborne else None

    return {
        "arrivals": arrivals,
        "departures": departures,
        "cruise": cruise,
        "top_airlines": top_airlines,
        "highest": f"{highest['callsign']} (FL{round(highest['alt']/100):03d})" if highest else "---",
        "fastest": f"{fastest['callsign']} ({fastest['gs']} KT)" if fastest else "---",
    }


async def fetch_cached_json(client: httpx.AsyncClient, key: str, url: str, ttl: int):
    now = time.time()
    if key in wx_cache and now - wx_cache[key][0] < ttl:
        return wx_cache[key][1]
    try:
        r = await client.get(url, headers=HEADERS, timeout=9.0)
        if r.status_code == 200:
            data = r.json()
            wx_cache[key] = (now, data)
            return data
    except Exception:
        pass
    return wx_cache.get(key, (0, None))[1]


async def fetch_weather_bundle(client: httpx.AsyncClient, icao: str):
    metar_raw = await fetch_cached_json(
        client, f"metar_{icao}", f"https://aviationweather.gov/api/data/metar?ids={icao}&format=json", 600
    )
    metar = None
    if isinstance(metar_raw, list) and metar_raw:
        m = metar_raw[0]
        metar = {
            "raw": m.get("rawOb", ""),
            "wdir": m.get("wdir"),
            "wspd": m.get("wspd"),
            "qnh": m.get("altim"),
            "fltCat": m.get("fltCat", "VFR"),
        }

    taf_raw = await fetch_cached_json(
        client, f"taf_{icao}", f"https://aviationweather.gov/api/data/taf?ids={icao}&format=json", 1200
    )
    taf = taf_raw[0].get("rawTAF", "") if isinstance(taf_raw, list) and taf_raw else None

    sig_raw = await fetch_cached_json(
        client, "isigmet_in", "https://aviationweather.gov/api/data/isigmet?format=json", 900
    )
    sigmets = []
    if isinstance(sig_raw, list):
        for s in sig_raw:
            coords = s.get("coords") or []
            pts = [[c["lat"], c["lon"]] for c in coords if "lat" in c and "lon" in c]
            if len(pts) < 3:
                continue
            if any(0 <= p[0] <= 40 and 55 <= p[1] <= 100 for p in pts):
                sigmets.append({
                    "hazard": s.get("hazard", "SIGMET"),
                    "qualifier": s.get("qualifier", ""),
                    "fir": s.get("firName", ""),
                    "raw": s.get("rawSigmet", ""),
                    "coords": pts,
                })
    return metar, taf, sigmets


async def fetch_feed(client: httpx.AsyncClient, url: str, name: str):
    try:
        r = await client.get(url, headers=HEADERS, timeout=9.0)
        r.raise_for_status()
        data = r.json()
        return name, data.get("ac") or data.get("aircraft") or []
    except Exception:
        return name, []


async def fetch_opensky_bbox(client: httpx.AsyncClient, icao: str, lat0: float, lon0: float):
    now = time.time()
    cached = opensky_cache.get(icao)
    if cached and now - cached[0] < OPENSKY_TTL_SEC:
        return "OPENSKY" if cached[1] else None, cached[1]

    # ~3.5 deg span keeps bounding box <= 25 sq deg (1 credit tier on OpenSky)
    span = 1.75
    url = (
        f"https://opensky-network.org/api/states/all"
        f"?lamin={lat0 - span:.4f}&lomin={lon0 - span:.4f}&lamax={lat0 + span:.4f}&lomax={lon0 + span:.4f}"
    )
    try:
        r = await client.get(url, headers=HEADERS, timeout=9.0)
        r.raise_for_status()
        states = r.json().get("states") or []
        normalized = []
        for s in states:
            if not isinstance(s, list) or len(s) < 12:
                continue
            hex_id = (s[0] or "").strip().upper()
            lon = s[5]
            lat = s[6]
            if not hex_id or lat is None or lon is None:
                continue
            on_ground = bool(s[8])
            baro_alt = s[7]
            alt_ft = "ground" if on_ground else (round(baro_alt * 3.28084) if isinstance(baro_alt, (int, float)) else 0)
            gs_kt = round((s[9] or 0) * 1.94384)
            vrate_fpm = round((s[11] or 0) * 196.85)
            normalized.append({
                "hex": hex_id,
                "flight": (s[1] or "").strip(),
                "lat": lat,
                "lon": lon,
                "alt_baro": alt_ft,
                "gs": gs_kt,
                "track": s[10] or 0,
                "baro_rate": vrate_fpm,
                "squawk": (s[14] or "").strip() if len(s) > 14 else "",
            })
        opensky_cache[icao] = (now, normalized)
        return "OPENSKY" if normalized else None, normalized
    except Exception:
        opensky_cache[icao] = (now, cached[1] if cached else [])
        return None, cached[1] if cached else []


async def poll_airspace():
    async with httpx.AsyncClient(follow_redirects=True) as client:
        while True:
            if state["updated_at"] > 0 and (time.time() - last_client_ping > IDLE_TIMEOUT_SEC):
                wake_event.clear()
                await wake_event.wait()

            sec = SECTORS[state["sector"]]
            lat0, lon0, elev0 = sec["lat"], sec["lon"], sec["elev_ft"]
            adsb_feeds = [
                (f"https://api.adsb.lol/v2/point/{lat0}/{lon0}/{RADIUS_NM}", "ADSB.LOL"),
                (f"https://opendata.adsb.fi/api/v3/lat/{lat0}/lon/{lon0}/dist/{RADIUS_NM}", "ADSB.FI"),
                (f"https://api.adsb.one/v2/point/{lat0}/{lon0}/{RADIUS_NM}", "ADSB.ONE"),
            ]
            try:
                adsb_results, (os_name, os_list) = await asyncio.gather(
                    asyncio.gather(*(fetch_feed(client, u, n) for u, n in adsb_feeds)),
                    fetch_opensky_bbox(client, sec["icao"], lat0, lon0),
                )

                merged: dict[str, dict] = {}
                active_sources = []

                for name, ac_list in adsb_results:
                    if ac_list:
                        active_sources.append(name)
                    for ac in ac_list:
                        hex_id = (ac.get("hex") or "").upper()
                        if not hex_id or ac.get("lat") is None or ac.get("lon") is None:
                            continue
                        if hex_id not in merged or (ac.get("flight") and not merged[hex_id].get("flight")):
                            merged[hex_id] = ac

                if os_list:
                    active_sources.append(os_name)
                    for ac in os_list:
                        hex_id = ac["hex"]
                        if hex_id not in merged:
                            merged[hex_id] = ac

                if not active_sources:
                    raise RuntimeError("All ADS-B feeds failed")

                parsed = []
                active_hexes = set(merged.keys())
                for hex_id, ac in merged.items():
                    lat, lon = ac["lat"], ac["lon"]
                    if hex_id not in trails:
                        trails[hex_id] = deque(maxlen=25)
                    trails[hex_id].append([lat, lon])

                    dist_nm, bearing = haversine_nm_and_bearing(lat0, lon0, lat, lon)
                    alt = ac.get("alt_baro", 0)
                    alt_num = alt if isinstance(alt, (int, float)) else 0
                    vrate = ac.get("baro_rate", 0) or 0
                    squawk = str(ac.get("squawk", "")).strip()
                    db_flags = ac.get("dbFlags", 0) or 0
                    ac_type = ac.get("t", "UNK")
                    cat_code = ac.get("category", "")
                    wake = "SUPER" if ac_type == "A388" else CATEGORY_MAP.get(cat_code, "")
                    phase = classify_phase(alt, vrate, dist_nm)

                    parsed.append({
                        "hex": hex_id,
                        "callsign": (ac.get("flight") or ac.get("r") or hex_id).strip(),
                        "reg": (ac.get("r") or "").strip(),
                        "type": ac_type,
                        "wake": wake,
                        "lat": lat,
                        "lon": lon,
                        "alt": alt,
                        "gs": round(ac.get("gs", 0) or 0),
                        "ias": ac.get("ias"),
                        "tas": ac.get("tas"),
                        "mach": ac.get("mach"),
                        "track": ac.get("track", 0) or 0,
                        "roll": ac.get("roll"),
                        "vrate": vrate,
                        "nav_alt": ac.get("nav_altitude_mcp"),
                        "nav_modes": ac.get("nav_modes") or [],
                        "oat": ac.get("oat"),
                        "wd": ac.get("wd"),
                        "ws": ac.get("ws"),
                        "phase": phase,
                        "ils_gs": calc_ils_glideslope(phase, alt_num, elev0, dist_nm),
                        "squawk": squawk,
                        "is_mil": bool(db_flags & 1),
                        "is_emerg": squawk in {"7700", "7600", "7500"},
                        "dist_nm": dist_nm,
                        "bearing": bearing,
                        "elev_deg": elevation_angle_deg(dist_nm, alt_num, elev0),
                        "trail": list(trails[hex_id]),
                    })

                for h in list(trails.keys()):
                    if h not in active_hexes:
                        del trails[h]

                parsed.sort(key=lambda x: x["dist_nm"])
                metar, taf, sigmets = await fetch_weather_bundle(client, sec["icao"])

                state["aircraft"] = parsed
                state["stats"] = compute_sector_stats(parsed)
                state["source"] = " + ".join(active_sources)
                state["metar"] = metar
                state["taf"] = taf
                state["runway_ops"] = calc_runway_ops(sec, metar)
                state["sigmets"] = sigmets
                state["updated_at"] = time.time()
                state["error"] = None
            except Exception as exc:
                state["error"] = str(exc)

            await asyncio.sleep(POLL_INTERVAL_SEC)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(poll_airspace())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/favicon.ico")
async def favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        '<circle cx="8" cy="8" r="6" fill="none" stroke="#00ff9d" stroke-width="2"/>'
        '<circle cx="8" cy="8" r="2" fill="#00ff9d"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/")
async def index():
    touch_activity()
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/radar")
async def radar_data():
    touch_activity()
    return JSONResponse(state)


@app.post("/api/sector/{icao}")
async def switch_sector(icao: str):
    touch_activity()
    icao = icao.upper()
    if icao not in SECTORS:
        return JSONResponse({"error": "Unknown sector"}, status_code=400)
    state["sector"] = icao
    state["sector_info"] = SECTORS[icao]
    trails.clear()
    return JSONResponse({"ok": True, "sector": icao})


@app.get("/api/intel/{hex_id}")
async def aircraft_intel(hex_id: str, callsign: str = ""):
    touch_activity()
    key = f"{hex_id.upper()}_{callsign.upper()}"
    if key in intel_cache:
        return JSONResponse(intel_cache[key])

    url = f"https://api.adsbdb.com/v0/aircraft/{hex_id.upper()}"
    if callsign and callsign.upper() != hex_id.upper():
        url += f"?callsign={callsign.upper()}"

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(url, headers=HEADERS)
            if r.status_code == 200:
                data = r.json().get("response", {})
                ac = data.get("aircraft") or {}
                fr = data.get("flightroute") or {}
                orig = fr.get("origin") or {}
                dest = fr.get("destination") or {}
                airline = fr.get("airline") or {}

                result = {
                    "manufacturer": ac.get("manufacturer", ""),
                    "model": ac.get("type", ""),
                    "registration": ac.get("registration", ""),
                    "owner": ac.get("registered_owner", ""),
                    "photo": ac.get("url_photo_thumbnail") or ac.get("url_photo") or "",
                    "airline": airline.get("name", ""),
                    "origin": f"{orig.get('iata_code') or orig.get('icao_code', '')} ({orig.get('municipality', '')})" if orig else "",
                    "destination": f"{dest.get('iata_code') or dest.get('icao_code', '')} ({dest.get('municipality', '')})" if dest else "",
                }
                intel_cache[key] = result
                return JSONResponse(result)
    except Exception:
        pass
    return JSONResponse({})
