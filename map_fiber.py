"""Fiber pollution map from geotagged photos (drone or phone).

Usage:
  python map_fiber.py photos_dir_or_files... [--out map_out] [--method unet|rules]
  python map_fiber.py photos/*.jpg --demo-gps 50.45,30.52   # test without real GPS

For every photo with GPS in EXIF: fiber density (detect_fiber.py rules or the
U-Net), then map_out/fiber_map.geojson and map_out/fiber_map.html (heat map
and points with the overlay in the popup; opens straight from disk, needs
internet for map tiles). DJI gimbal pitch and relative altitude are read
from XMP when present.

Photos sent through messengers lose EXIF: copy the original files.
--demo-gps puts photos without GPS on a fake 30 m grid around the given
point, only to try the pipeline; such points are marked "gps": "demo".
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import exifread

ROOT = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng"}


def gps(path: Path) -> dict | None:
    with open(path, "rb") as f:
        tags = exifread.process_file(f, details=False)
    if "GPS GPSLatitude" not in tags:
        return None

    def deg(tag, ref):
        d, m, s = (float(x.num) / float(x.den) for x in tags[tag].values)
        v = d + m / 60 + s / 3600
        return -v if str(tags.get(ref, "")).strip() in ("S", "W") else v

    out = {"lat": deg("GPS GPSLatitude", "GPS GPSLatitudeRef"),
           "lon": deg("GPS GPSLongitude", "GPS GPSLongitudeRef")}
    if "GPS GPSAltitude" in tags:
        a = tags["GPS GPSAltitude"].values[0]
        out["alt_m"] = round(float(a.num) / float(a.den), 1)
    if "EXIF DateTimeOriginal" in tags:
        out["time"] = datetime.strptime(str(tags["EXIF DateTimeOriginal"]), "%Y:%m:%d %H:%M:%S").isoformat()
    head = path.read_bytes()[:200_000]  # DJI XMP sits near the start of the file
    for key, name in (("GimbalPitchDegree", "gimbal_pitch"), ("RelativeAltitude", "rel_alt_m")):
        m = re.search(rb'drone-dji:%s="([-+0-9.]+)"' % key.encode(), head)
        if m:
            out[name] = float(m.group(1))
    return out


def scorer(method: str, out_dir: Path):
    if method == "rules":
        from detect_fiber import analyse
        return lambda p: analyse(p, out_dir)["density"], "{stem}_overlay.jpg"

    sys.path.insert(0, str(ROOT / "unet"))
    import cv2
    import numpy as np
    from detect_fiber import load
    from model import device, load_model
    from predict import DEFAULT_MODEL, segment

    dev = device()
    model = load_model(str(DEFAULT_MODEL), dev)

    def score(p: Path) -> float:
        img = load(p)
        fiber, power, s = segment(model, img, dev)
        ov = img.copy()
        ov[fiber] = (0, 0, 255)
        ov[power] = (255, 200, 0)
        cv2.imwrite(str(out_dir / f"{p.stem}_unet.jpg"), np.hstack([img, ov]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return s["density"]

    return score, "{stem}_unet.jpg"


HTML = """<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><title>Мапа волокна</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
<style>html,body,#map{height:100%;margin:0;font:13px system-ui,sans-serif}
#info{position:absolute;z-index:1000;top:10px;right:10px;background:#fff;padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px #0005;max-width:260px}
.leaflet-popup-content img{width:320px}</style></head>
<body><div id="map"></div><div id="info"></div>
<script>
const DATA = __DATA__;
const map = L.map('map');
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 20, attribution: '&copy; OpenStreetMap'}).addTo(map);
const f = DATA.features, max = Math.max(1, ...f.map(x => x.properties.density));
L.heatLayer(f.map(x => [x.geometry.coordinates[1], x.geometry.coordinates[0], x.properties.density / max]),
  {radius: 35, blur: 25, maxZoom: 18}).addTo(map);
const color = d => d / max > 0.66 ? '#d7191c' : d / max > 0.33 ? '#fdae61' : '#1a9641';
const pts = f.map(x => {
  const p = x.properties, [lon, lat] = x.geometry.coordinates;
  return L.circleMarker([lat, lon], {radius: 6, color: '#000', weight: 1, fillColor: color(p.density), fillOpacity: 0.9})
    .bindPopup(`<b>${p.photo}</b><br>щільність ${p.density}${p.gps === 'demo' ? ' <b>(демо-координати)</b>' : ''}` +
      (p.time ? `<br>${p.time}` : '') + (p.gimbal_pitch !== undefined ? `<br>підвіс ${p.gimbal_pitch}°` : '') +
      `<br><a href="${p.overlay}" target="_blank"><img src="${p.overlay}"></a>`, {maxWidth: 340})
    .addTo(map);
});
if (pts.length) map.fitBounds(L.featureGroup(pts).getBounds().pad(0.3)); else map.setView([49, 31], 6);
document.getElementById('info').innerHTML = `<b>Мапа волокна</b><br>${f.length} фото, метод: ${DATA.method}<br>` +
  `щільність = px лінії на 1000 px²<br>` + (f.some(x => x.properties.gps === 'demo') ? '<b>Є демо-координати: не реальні місця</b>' : '');
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="map_out")
    ap.add_argument("--method", choices=["unet", "rules"],
                    default="unet" if (ROOT / "unet" / "fiber_unet.pt").exists() else "rules")
    ap.add_argument("--demo-gps", help="lat,lon: fake grid for photos without GPS (testing only)")
    args = ap.parse_args()

    files = []
    for i in map(Path, args.inputs):
        files += sorted(p for p in i.rglob("*") if p.suffix.lower() in EXTS) if i.is_dir() else [i]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    score, overlay = scorer(args.method, out)

    feats, skipped, demo_i = [], [], 0
    for p in files:
        g = gps(p)
        if g is None and args.demo_gps:
            lat0, lon0 = map(float, args.demo_gps.split(","))
            g = {"lat": lat0 + (demo_i // 4) * 0.00027, "lon": lon0 + (demo_i % 4) * 0.00042, "gps": "demo"}
            demo_i += 1
        if g is None:
            skipped.append(p.name)
            continue
        d = score(p)
        lat, lon = g.pop("lat"), g.pop("lon")
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                      "properties": {"photo": p.name, "density": d, "overlay": overlay.format(stem=p.stem), **g}})
        print(f"{p.name}: {lat:.6f}, {lon:.6f}  density {d}")

    data = {"type": "FeatureCollection", "method": args.method, "features": feats}
    (out / "fiber_map.geojson").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    (out / "fiber_map.html").write_text(HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    print(f"{len(feats)} on the map -> {out / 'fiber_map.html'}")
    if skipped:
        print(f"no GPS, skipped {len(skipped)}: {' '.join(skipped)}")


if __name__ == "__main__":
    main()
