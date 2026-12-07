"""FastAPI entrypoint for the isolated typography portrait engine.

Phase 1: project structure + health endpoint.
Phase 2: image upload -> silhouette / edge / landmark debug images.
Later phases add /render.
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import json
import re
import time
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import Cookie, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import admin as admin_mod
from . import orders as orders_db
from . import redemption as redeem_db
from . import moderation
from . import suggest
from . import printful, products
from . import gallery_catalog
from . import content as gallery_content
from . import examples_content
from .config import (
    BIOMETRIC_CONSENT_VERSION,
    BLOCKED_REGIONS,
    CONSENT_RETENTION_DAYS,
    CURRENCY,
    ENABLE_DEBUG_ENDPOINTS,
    GALLERY_ENABLED,
    REDEEM_ENABLED,
    REDEEM_BRAND,
    WORD_VARIETY,
    STUDIO_BREATHE,
    RENDER_CONCURRENCY,
    WOVEN_ENABLED,
    DATA_DIR,
    DOWNLOAD_PNG_WIDTH,
    DOWNLOAD_PRICE_CENTS,
    GEO_COUNTRY_HEADER,
    GEO_REGION_HEADER,
    MAX_IMAGE_MP,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    LOUPE_PNG_WIDTH,
    META_CAPI_ACCESS_TOKEN,
    META_PIXEL_ID,
    OUTPUTS_DIR,
    PINTEREST_AD_ACCOUNT_ID,
    PINTEREST_CAPI_ACCESS_TOKEN,
    PINTEREST_TAG_ID,
    PREVIEW_PNG_WIDTH,
    OPS_PREVIEW_MAX_PX,
    PRINTFUL_API_TOKEN,
    PRINTFUL_CONFIRM,
    PRIVATE_DIR,
    PUBLIC_BASE_URL,
    RETENTION_DAYS,
    STATIC_DIR,
    STRIPE_SECRET_KEY,
    STRIPE_WEBHOOK_SECRET,
    UMAMI_HOST,
    UMAMI_HOSTNAME,
    UMAMI_WEBSITE_ID,
    RenderConfig,
)
from .pipeline.analyze import analyze_image
from .pipeline.capabilities import probe
from .pipeline.debugviz import render_debug_set
from .pipeline.edges import detect_edges
from .pipeline.landmarks import detect_landmarks, haar_face_bbox
from .pipeline.pathgen import catmull_rom_to_bezier_d
from .pipeline.portrait import build_portrait
from .pipeline.preprocess import load_and_normalize
from .pipeline.quality import assess_portrait_input
from .pipeline.raster import write_png
from .pipeline.silhouette import extract_silhouette
from .pipeline.svgbuild import SvgDoc, validate_svg
from .pipeline.tonal import _PRINT_ASPECT
from .pipeline.warnings import WarningCollector


def _parse_words(words: Optional[str], words_json: Optional[str]) -> List[str]:
    """Accept words as a JSON array string, or split on commas, newlines AND
    spaces. Splitting on whitespace matters: a space-separated list like
    "grace brilliant mom" must become separate words, not one glued-together
    token that only fits the widest part of the silhouette."""
    if words_json:
        try:
            data = json.loads(words_json)
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
        except json.JSONDecodeError:
            pass
    if words:
        raw = words.replace(",", " ").replace("\n", " ")
        return [w for w in raw.split() if w]
    return []

# Stroke styling for region debug output (hex only).
_REGION_COLORS = {
    "silhouette": "#000000",
    "jaw_line": "#005f73",
    "brow_line": "#bb3e03",
    "lip_line": "#d00000",
}

app = FastAPI(title="Typography Portrait Engine", version=__version__)

import mimetypes as _mimetypes
_mimetypes.add_type("image/webp", ".webp")   # some hosts lack webp in the mimetypes DB -> served as octet-stream

# Gallery card art with a WRITABLE override. /app/static is mounted read-only in
# prod (art ships baked into the image), so the admin Studio publishes a new preview
# to /app/private (writable) instead. This route is registered BEFORE the /static
# mount so it intercepts these specific files: an item with a studio override serves
# it (live, no rebuild); everything else falls through to the baked-in static file.
@app.get("/static/gallery/art/{item_id}.png")
def _gallery_art_override(item_id: str):
    from .config import PRIVATE_DIR as _PRIV
    if ".." in item_id or "/" in item_id:
        raise HTTPException(status_code=404, detail="not found")
    override = _PRIV / "gallery" / "_preview" / f"{item_id}.png"
    baked = STATIC_DIR / "gallery" / "art" / f"{item_id}.png"
    target = override if override.exists() else baked
    if not target.exists():
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(str(target), media_type="image/png")


class _RevalidatingStatic(StaticFiles):
    """StaticFiles, with every page told to revalidate before reuse.

    Plain StaticFiles sends no Cache-Control, so a browser keeps index.html for a
    heuristic tenth of its age and shows the OLD studio after a deploy until someone
    presses Ctrl+F5. Twice in September a new style card "was missing" on staging for
    exactly that reason. `no-cache` means "ask first": the browser still sends the
    ETag it holds, and an unchanged page answers 304 in a few bytes. Images, fonts and
    the rest keep the default: they are large, rarely change, and are versioned by name.
    """

    async def get_response(self, path: str, scope):  # type: ignore[override]
        resp = await super().get_response(path, scope)
        if path.endswith((".html", ".js", ".css")):
            resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
if STATIC_DIR.exists():
    app.mount("/static", _RevalidatingStatic(directory=str(STATIC_DIR)), name="static")


@app.get("/pixel-config.js")
def pixel_config_js():
    """Client-side pixel ids as a tiny JS object, for static/tracking.js to load.
    Routed outside /static (which is a plain file mount) so it can read the env-var
    ids at request time; neither id is secret (both ship in the browser either way).
    Not cached long, so flipping the env var takes effect without a redeploy wait."""
    body = (
        "window.TRACKING={meta:" + json.dumps(META_PIXEL_ID or "") +
        ",pinterest:" + json.dumps(PINTEREST_TAG_ID or "") + "};"
    )
    return Response(body, media_type="application/javascript",
                     headers={"Cache-Control": "public, max-age=300"})


def _tracking_scripts() -> str:
    """<script> tags to include /pixel-config.js + static/tracking.js on a server-
    rendered page. Always present; both scripts are cheap no-ops with no ids set."""
    return '<script src="/pixel-config.js"></script><script src="/static/tracking.js"></script>'


def _not_found_page(request: Request) -> str:
    """A gentle, brand-aware HTML 404 (memorial brand gets softer wording + a home
    link; gallery brands offer the collection). Only served to browsers."""
    b = _trust_brand(request.headers.get("host", ""))
    has_gallery = GALLERY_ENABLED and b["kind"] != "memorial"
    if b["kind"] == "memorial":
        msg = "The page you were looking for isn&rsquo;t here &mdash; a link may have changed or expired."
        cta_href, cta = "/", f"Return to {b['name']}"
    elif has_gallery:
        msg = "The page you were looking for isn&rsquo;t here. It may have moved, or the link is out of date."
        cta_href, cta = "/gallery", "Browse the collection"
    else:
        msg = "The page you were looking for isn&rsquo;t here. It may have moved, or the link is out of date."
        cta_href, cta = b["home"], f"Go to {b['name']}"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='robots' content='noindex'>" + _fav_links(b["fav"]) +
        f"<title>Page not found &middot; {b['name']}</title><style>"
        "*{box-sizing:border-box}body{margin:0;min-height:100dvh;display:flex;align-items:center;"
        "justify-content:center;background:#f5f1e8;color:#221d16;padding:24px;text-align:center;"
        "font:16px/1.6 system-ui,-apple-system,'Segoe UI',sans-serif}.w{max-width:460px}"
        ".bm{font-family:'Palatino Linotype',Palatino,Georgia,serif;font-size:22px;font-weight:600;color:#1a2b52;"
        "text-decoration:none;display:inline-block;margin-bottom:26px}"
        "h1{font-family:'Palatino Linotype',Palatino,Georgia,serif;font-weight:600;font-size:30px;margin:0 0 10px;color:#221d16}"
        ".c{font-family:'Palatino Linotype',Palatino,Georgia,serif;font-size:13px;letter-spacing:.22em;"
        "text-transform:uppercase;color:#a9812f;font-weight:600;margin:0 0 6px}"
        "p{color:#5b5346;margin:0 0 26px}a.btn{display:inline-block;background:#1a2b52;color:#fff;text-decoration:none;"
        "border-radius:10px;padding:13px 26px;font-weight:600}</style></head><body><div class='w'>"
        f"<a class='bm' href='{b['home']}'>{b['name']}</a>"
        "<p class='c'>Page not found</p><h1>This page isn&rsquo;t here.</h1>"
        f"<p>{msg}</p><a class='btn' href='{cta_href}'>{cta} &rarr;</a>"
        "</div></body></html>"
    )


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Serve a branded HTML 404 to browsers; keep JSON for API/fetch clients and for
    every other status, so existing programmatic error contracts are unchanged."""
    if exc.status_code == 404 and "text/html" in (request.headers.get("accept", "") or "").lower():
        try:
            return HTMLResponse(_not_found_page(request), status_code=404)
        except Exception:  # noqa: BLE001 — never let the error page itself error out
            pass
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

# Gather (crowd-sourced words) — ADDITIVE + FLAG-GATED. Mounted only when
# TYPO_GATHER_ENABLED is on, so it is entirely inert in production by default and
# cannot affect the studio/checkout paths. See app/gather.py + the spec.
try:
    from .config import GATHER_ENABLED
    if GATHER_ENABLED:
        from . import gather as _gather
        _gather.init_db()
        app.include_router(_gather.router)
except Exception as _e:  # never let an optional feature break app startup
    import logging as _logging
    _logging.getLogger("typortrait").warning("gather feature not mounted: %s", _e)

# Phase C: admin review dashboard + email notifications for consented reels.
app.include_router(admin_mod.router)


def _cleanup_old_files() -> int:
    """Delete previews and stored job inputs older than the retention window so
    the Privacy Policy's deletion statement stays accurate. Consent records are
    kept on a SEPARATE, much longer window (CONSENT_RETENTION_DAYS): they are the
    evidence we must retain to demonstrate consent + the age/guardian attestation,
    and they hold no biometric data (the photo they relate to is deleted on the
    short window). Returns count removed."""
    import time
    now = time.time()
    photo_cutoff = now - RETENTION_DAYS * 86400
    consent_cutoff = now - CONSENT_RETENTION_DAYS * 86400
    removed = 0
    for d in (OUTPUTS_DIR, PRIVATE_DIR):
        try:
            for f in d.iterdir():
                try:
                    if not f.is_file():
                        continue
                    is_consent = f.name.endswith(".consent.json") or f.name.endswith(".biometric_consent.json")
                    cutoff = consent_cutoff if is_consent else photo_cutoff
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                        removed += 1
                except OSError:
                    pass
        except OSError:
            pass
    return removed


@app.on_event("startup")
def _start_retention_sweeper() -> None:
    """Run the cleanup at startup, then every 12 hours, in a daemon thread."""
    import threading, time

    def loop():
        while True:
            try:
                _cleanup_old_files()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(12 * 3600)

    threading.Thread(target=loop, daemon=True).start()


@app.on_event("startup")
def _init_orders_db() -> None:
    """Create the orders table if missing. Safe to call repeatedly; needed for
    the print-on-demand order lifecycle (no-op for the digital-only path)."""
    try:
        orders_db.init_db()
    except Exception:  # noqa: BLE001
        pass
    # Redemption codes DB — only touched when the feature is enabled, so it stays
    # entirely inert (no file created) in prod until TYPO_REDEEM_ENABLED is set.
    if REDEEM_ENABLED:
        try:
            redeem_db.init_db()
        except Exception:  # noqa: BLE001
            pass


@app.on_event("startup")
def _warm_render_models() -> None:
    """Cold-load the MediaPipe face-mesh + selfie-segmentation models at boot, in a
    daemon thread, so the FIRST real user render doesn't pay the multi-second model
    load (which can blow the request timeout right after a deploy). Seeds the
    analysis cache with a throwaway synthetic image; harmless if it fails."""
    import threading

    def warm():
        try:
            import cv2
            import numpy as np
            from .pipeline.warnings import WarningCollector
            img = np.full((256, 256, 3), 210, np.uint8)
            cv2.circle(img, (128, 122), 66, (140, 140, 140), -1)   # rough head shape
            ok, buf = cv2.imencode(".png", img)
            if ok:
                _cached_analyze(buf.tobytes(), RenderConfig(), WarningCollector())
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=warm, daemon=True).start()


@app.on_event("startup")
def _start_admin_services() -> None:
    """Promote any legacy .queue markers to .review.json records, then start
    the background email scanner that notifies the admin of new queued reels."""
    try:
        admin_mod.migrate_legacy_queue_markers()
    except Exception:  # noqa: BLE001
        pass
    admin_mod.start_scanner()


def _brand_blurb(b: dict) -> str:
    """One-line brand description reused for schema / OG / llms.txt."""
    return {
        "memorial": "Memorial portraits made entirely from the words that describe someone you love — a lasting keepsake made from a photograph.",
        "faith": "Sacred Christian portraits created entirely from words of Scripture, devotion and tradition.",
    }.get(b["kind"], "Portraits made entirely from the words that describe their subject, created from a photograph.")


def _brand_og_image(base: str, b: dict) -> str:
    """A representative absolute image URL for OG tags / schema logo."""
    p = ("/static/lovedinwords/keepsake-scene.jpg" if b["kind"] == "memorial"
         else "/static/gallery/art/jesus-good-shepherd.png")
    return f"{base}{p}"


def _org_website_schema(base: str, b: dict) -> list:
    """Organization + WebSite JSON-LD nodes, shared across a brand's pages so AI
    engines and search resolve the brand as a single entity."""
    org = {
        "@type": "Organization", "@id": f"{base}/#org",
        "name": b["name"], "url": f"{base}/",
        "description": _brand_blurb(b),
        "email": b["support"], "logo": _brand_og_image(base, b),
        "parentOrganization": {"@type": "Organization", "name": "Typortrait"},
    }
    web = {"@type": "WebSite", "@id": f"{base}/#website",
           "name": b["name"], "url": f"{base}/", "publisher": {"@id": f"{base}/#org"}}
    return [org, web]


def _ba_slider_html(before: str = "/static/lovedinwords/before.jpg",
                    after: str = "/static/lovedinwords/after.jpg",
                    caption: str = "") -> str:
    """Self-contained before/after drag-slider (HTML + CSS + JS, no libraries). The two
    images are overlaid, so they must share an aspect ratio (the LiW pair is 4:5). A
    full-cover, transparent range input drives the reveal — giving mouse, touch AND
    keyboard control — and if JS is off it simply shows the finished 'after' portrait.
    Drop into any server-rendered page; one instance per page is expected."""
    cap = f'<p class="bfa-cap">{caption}</p>' if caption else ""
    return f'''<style>
.bfa{{position:relative;width:100%;max-width:440px;margin:0 auto;aspect-ratio:4/5;border-radius:12px;overflow:hidden;line-height:0;
 box-shadow:0 24px 44px -26px rgba(30,22,14,.5);user-select:none;-webkit-user-select:none;background:#e9e2d6}}
.bfa .bfa-base{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block}}
.bfa .bfa-top{{position:absolute;top:0;left:0;width:100%;height:100%;object-fit:cover;display:block;
 clip-path:inset(0 calc(100% - var(--p,50%)) 0 0)}}
.bfa .bfa-line{{position:absolute;top:0;bottom:0;left:var(--p,50%);width:2px;margin-left:-1px;
 background:rgba(255,255,255,.92);box-shadow:0 0 8px rgba(0,0,0,.35);pointer-events:none}}
.bfa .bfa-knob{{position:absolute;top:50%;left:var(--p,50%);width:42px;height:42px;margin:-21px 0 0 -21px;
 border-radius:50%;background:#fff;display:flex;align-items:center;justify-content:center;
 box-shadow:0 3px 12px rgba(0,0,0,.4);pointer-events:none}}
.bfa .bfa-tag{{position:absolute;bottom:12px;font:600 10.5px/1 system-ui,sans-serif;letter-spacing:.11em;
 text-transform:uppercase;color:#fff;background:rgba(27,35,64,.72);padding:5px 10px;border-radius:20px;pointer-events:none}}
.bfa .bfa-l{{left:12px}}
.bfa .bfa-r{{right:12px}}
.bfa .bfa-rng{{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize;
 -webkit-appearance:none;appearance:none;background:transparent}}
.bfa .bfa-rng::-webkit-slider-thumb{{-webkit-appearance:none;appearance:none;width:46px;height:46px;cursor:ew-resize}}
.bfa .bfa-rng::-moz-range-thumb{{width:46px;height:46px;border:none;opacity:0;cursor:ew-resize}}
.bfa-cap{{text-align:center;color:#6f6a5f;font-size:13.5px;line-height:1.5;margin:12px auto 0;max-width:34em}}
</style>
<div class="bfa">
 <img class="bfa-base" src="{_v(after)}" alt="The same face, formed entirely from the words that describe them">
 <img class="bfa-top" src="{_v(before)}" alt="A favorite photograph">
 <div class="bfa-line"></div>
 <div class="bfa-knob"><svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M10 7 5 12l5 5M14 7l5 5-5 5" stroke="#1b2340" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
 <span class="bfa-tag bfa-l">Their photo</span>
 <span class="bfa-tag bfa-r">In words</span>
 <input class="bfa-rng" type="range" min="0" max="100" value="50" aria-label="Drag to reveal the word portrait">
</div>
{cap}
<script>
(function(){{
 var s=document.querySelectorAll('.bfa');
 for(var i=0;i<s.length;i++){{(function(el){{
  if(el.dataset.bfaInit)return; el.dataset.bfaInit='1';
  var r=el.querySelector('.bfa-rng');
  var u=function(){{el.style.setProperty('--p', r.value+'%');}};
  r.addEventListener('input',u); u();
 }})(s[i]);}}
}})();
</script>'''


def _liw_landing_html(request: Request) -> str:
    """The Loved in Words marketing landing page (memorial brand). Grief-sensitive
    hero + before/after + how-it-works + keepsake, driving to the studio ('Create a
    tribute') and to /redeem ('Have a gift code?'). Server-rendered so it's crawlable
    and social-shareable; images are the approved EverLoved demo pair."""
    b = _trust_brand(request.headers.get("host", "") or "lovedinwords")
    name = b["name"]                                   # "Loved in Words"
    base = _req_base(request)
    og = PUBLIC_BASE_URL.rstrip("/") or base
    create = "/static/index.html?brand=lovedinwords"
    hero_img = "/static/lovedinwords/keepsake-scene.jpg"
    # Structured data: Organization + WebSite + the memorial-portrait Product with its
    # three price points (digital / framed / family), so search + AI engines can read
    # the entity, the offering and the prices cleanly.
    _dig = products.price_for(products.get("digital"), True)[0] / 100
    _fr = products.price_for(products.get("framed_16x20"), True)[0] / 100
    _fam = products.price_for(products.get("bundle_family"), True)[0] / 100
    _graph = _org_website_schema(base, b)
    _graph.append({
        "@type": "Product",
        "name": f"{name} — Memorial Word Portrait",
        "description": _brand_blurb(b),
        "brand": {"@id": f"{base}/#org"},
        "image": f"{og}{hero_img}",
        "offers": {
            "@type": "AggregateOffer", "priceCurrency": "USD",
            "lowPrice": f"{_dig:.2f}", "highPrice": f"{_fam:.2f}", "offerCount": 3,
            "availability": "https://schema.org/InStock",
            "offers": [
                {"@type": "Offer", "name": "Digital download", "priceCurrency": "USD",
                 "price": f"{_dig:.2f}", "availability": "https://schema.org/InStock", "url": f"{base}/"},
                {"@type": "Offer", "name": "16x20 framed print", "priceCurrency": "USD",
                 "price": f"{_fr:.2f}", "availability": "https://schema.org/InStock", "url": f"{base}/"},
                {"@type": "Offer", "name": "Family set", "priceCurrency": "USD",
                 "price": f"{_fam:.2f}", "availability": "https://schema.org/InStock", "url": f"{base}/"},
            ],
        },
    })
    schema_ld = json.dumps({"@context": "https://schema.org", "@graph": _graph})
    return f'''<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} &mdash; Memorial portraits made from the words you loved them by</title>
<meta name="description" content="{name} turns a favorite photograph into a portrait made entirely of the words that describe someone you love — a lasting memorial keepsake. Digital download, archival prints and framed pieces.">
<link rel="canonical" href="{base}/">
{_fav_links(b["fav"])}
<meta property="og:type" content="website">
<meta property="og:site_name" content="{name}">
<meta property="og:title" content="{name} — remembered in their own words">
<meta property="og:description" content="A favorite photograph, made into a portrait woven from the words that describe someone you love.">
<meta property="og:image" content="{og}{hero_img}">
<meta property="og:url" content="{base}/">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{name} — remembered in their own words">
<meta name="twitter:description" content="A favorite photograph, made into a portrait woven from the words that describe someone you love.">
<meta name="twitter:image" content="{og}{hero_img}">
<script type="application/ld+json">{schema_ld}</script>
<style>
 :root{{--bg:#f7f4ef;--card:#fff;--ink:#22283a;--mut:#6f6a5f;--line:#e6ddcf;--navy:#1b2340;--rose:#b25b56;--gold:#a9812f}}
 *{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}}
 .serif{{font-family:"Palatino Linotype","Book Antiqua",Palatino,Georgia,serif}}
 a{{color:var(--navy)}}.wrap{{max-width:1120px;margin:0 auto;padding:0 22px}}
 header{{display:flex;align-items:center;justify-content:space-between;padding:18px 0}}
 .brand{{display:flex;align-items:center;gap:9px;text-decoration:none;flex-shrink:0}}
 .brand .nm{{font-family:"Palatino Linotype",Palatino,Georgia,serif;font-size:21px;font-weight:600;color:var(--navy);white-space:nowrap}}
 header nav a{{font-size:14px;color:var(--mut);text-decoration:none;margin-left:18px;white-space:nowrap}}
 header nav a:hover{{color:var(--navy)}}
 /* Narrow screens (iPhone): the brand + nav don't fit one row, so the labels wrapped
    mid-word ("Loved in / Words", "Redeem a / code"). white-space:nowrap keeps each label
    intact at every width; here we also stack -- brand centered on top, nav centered on its
    own line -- so nothing collides. */
 @media(max-width:640px){{
   header{{flex-direction:column;gap:12px;padding:14px 0}}
   header nav{{display:flex;flex-wrap:wrap;justify-content:center;gap:6px 22px}}
   header nav a{{margin:0}}
 }}
 .hero{{display:grid;grid-template-columns:1.05fr .95fr;gap:46px;align-items:center;padding:26px 0 44px}}
 @media(max-width:820px){{.hero{{grid-template-columns:1fr;gap:26px;padding:8px 0 30px}}}}
 .eyebrow{{font-size:12px;letter-spacing:.22em;text-transform:uppercase;color:var(--gold);font-weight:600}}
 .hero h1{{font-family:"Palatino Linotype",Palatino,Georgia,serif;font-weight:600;font-size:clamp(32px,4.8vw,50px);line-height:1.08;margin:14px 0 14px;text-wrap:balance}}
 .hero p.lead{{font-size:18.5px;line-height:1.6;color:#4a4638;margin:0 0 26px;max-width:33em}}
 .cta{{display:flex;flex-wrap:wrap;gap:12px;align-items:center}}
 .btn{{display:inline-block;background:var(--navy);color:#fff;text-decoration:none;border-radius:12px;padding:15px 26px;font-size:16px;font-weight:600}}
 .btn:hover{{background:#26315c}}
 .btn2{{display:inline-block;color:var(--navy);text-decoration:none;border:1px solid var(--line);border-radius:12px;padding:14px 22px;font-size:15px;font-weight:600;background:#fff}}
 .btn2:hover{{border-color:var(--navy)}}
 .reassure{{margin:16px 0 0;font-size:13.5px;color:var(--mut)}}
 .heroart{{margin:0}}.heroart img{{width:100%;border-radius:12px;display:block;box-shadow:0 40px 70px -34px rgba(30,22,14,.55)}}
 section.band{{border-top:1px solid var(--line);padding:44px 0}}
 h2.sec{{font-family:"Palatino Linotype",Palatino,Georgia,serif;font-weight:600;font-size:clamp(24px,3.2vw,32px);text-align:center;margin:0 0 8px;color:var(--navy)}}
 p.seclead{{text-align:center;color:var(--mut);max-width:44em;margin:0 auto 30px;font-size:16.5px}}
 .ba{{display:grid;grid-template-columns:1fr auto 1fr;gap:22px;align-items:center;max-width:760px;margin:0 auto}}
 @media(max-width:640px){{.ba{{grid-template-columns:1fr;gap:14px}}.ba .arrow{{transform:rotate(90deg)}}}}
 .ba figure{{margin:0;text-align:center}}.ba img{{width:100%;border-radius:10px;display:block;box-shadow:0 24px 44px -26px rgba(30,22,14,.5)}}
 .ba figcaption{{font-size:12.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);margin-top:10px}}
 .ba .arrow{{font-size:26px;color:var(--rose)}}
 .ba-note{{text-align:center;color:#4a4638;font-style:italic;max-width:40em;margin:24px auto 0;font-size:17px}}
 .steps{{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;max-width:940px;margin:0 auto}}
 @media(max-width:720px){{.steps{{grid-template-columns:1fr;gap:18px}}}}
 .step{{text-align:center}}.step .n{{width:38px;height:38px;border-radius:50%;background:var(--navy);color:#fff;
  font-weight:700;display:flex;align-items:center;justify-content:center;margin:0 auto 12px;font-size:16px}}
 .step h3{{font-family:"Palatino Linotype",Palatino,Georgia,serif;font-weight:600;font-size:20px;margin:0 0 6px;color:var(--ink)}}
 .step p{{color:var(--mut);font-size:15px;margin:0}}
 .keep{{display:grid;grid-template-columns:.9fr 1.1fr;gap:44px;align-items:center;max-width:1000px;margin:0 auto}}
 @media(max-width:820px){{.keep{{grid-template-columns:1fr;gap:24px}}}}
 .keep img{{width:100%;border-radius:12px;display:block;box-shadow:0 34px 60px -32px rgba(30,22,14,.5)}}
 .keep ul{{list-style:none;padding:0;margin:14px 0 0}}.keep li{{padding:9px 0 9px 28px;position:relative;font-size:16.5px;border-bottom:1px solid var(--line)}}
 .keep li:before{{content:"\\2665";position:absolute;left:0;color:var(--rose)}}
 .keep .kprice{{margin:20px 0 4px;font-size:16px;color:var(--ink)}}.keep .kprice b{{color:var(--navy);font-weight:600}}
 .keep .knote{{margin:0;font-size:13.5px;color:var(--mut)}}
 .closing{{text-align:center;padding:52px 0}}
 .closing h2{{font-family:"Palatino Linotype",Palatino,Georgia,serif;font-weight:600;font-size:clamp(26px,3.4vw,36px);margin:0 0 10px;color:var(--navy)}}
 .closing p{{color:var(--mut);margin:0 0 24px}}.closing .cta{{justify-content:center}}
 footer{{border-top:1px solid var(--line);padding:26px 0 64px;color:var(--mut);font-size:13.5px;text-align:center}}
 footer nav{{margin-bottom:8px}}footer nav a{{margin:0 6px;color:var(--mut);text-decoration:none}}footer nav a:hover{{color:var(--navy)}}
 footer .op{{margin-top:8px;font-size:12.5px;opacity:.85}}
</style></head><body>
<div class="wrap">
 <header>
  <a class="brand" href="/">
   <svg viewBox="0 0 64 64" width="26" height="26" fill="none" aria-hidden="true"><path d="M32 54s-1.2-1-3.3-2.7C16.8 41.7 8 34 8 23.8 8 16.6 13.4 11 20.4 11c4.3 0 8.5 2.2 11.6 6.1C35.1 13.2 39.3 11 43.6 11 50.6 11 56 16.6 56 23.8 56 34 47.2 41.7 35.3 51.3 33.2 53 32 54 32 54z" stroke="#b25b56" stroke-width="3.3" stroke-linejoin="round"/></svg>
   <span class="nm">{name}</span>
  </a>
  <nav><a href="/about">About</a><a href="/faq">FAQ</a><a href="/redeem">Redeem a code</a></nav>
 </header>

 <div class="hero">
  <div class="herotext">
   <div class="eyebrow">A Lasting Tribute</div>
   <h1>Someone you love, remembered in their own words.</h1>
   <p class="lead">{name} turns a favorite photograph into a portrait made entirely of the words that
    describe them &mdash; their name, the roles they filled, the qualities you&rsquo;ll always carry.</p>
   <div class="cta">
    <a class="btn" href="{create}">Create a tribute</a>
    <a class="btn2" href="/redeem">Have a gift code? Redeem it</a>
   </div>
   <p class="reassure">Free preview &middot; Private &amp; secure &middot; No payment until you love the result</p>
  </div>
  <figure class="heroart"><img src="{hero_img}" alt="A memorial word portrait framed on a dresser"></figure>
 </div>
</div>

<section class="band"><div class="wrap">
 <h2 class="sec">From a photograph, to a portrait of who they were</h2>
 {_ba_slider_html()}
 <figure style="max-width:440px;margin:18px auto 0;text-align:center">
  <img src="/static/lovedinwords/after-loupe.jpg" loading="lazy"
       alt="Close-up of the portrait, showing it is made entirely of words"
       style="width:150px;height:150px;border-radius:50%;display:block;margin:0 auto;
              border:2px solid rgba(255,255,255,.55);box-shadow:0 5px 16px rgba(0,0,0,.25)">
  <figcaption style="color:#6f6a5f;font-size:13.5px;line-height:1.5;margin-top:10px">Every line is a word about them.</figcaption>
 </figure>
 <p class="ba-note">Step close and the likeness dissolves into words &mdash; <i>grandmother, wise, gentle, beloved</i>.
  Step back, and their face returns.</p>
</div></section>

<section class="band"><div class="wrap">
 <h2 class="sec">How it works</h2>
 <div class="steps">
  <div class="step"><div class="n">1</div><h3>Share a photo</h3><p>A clear, front-facing photo of the one person you&rsquo;re remembering.</p></div>
  <div class="step"><div class="n">2</div><h3>Choose the words</h3><p>Their name, roles and the qualities you loved. Have an obituary or eulogy? Paste it and we&rsquo;ll gently draw the words from it.</p></div>
  <div class="step"><div class="n">3</div><h3>Receive your keepsake</h3><p>A high-resolution download with matching phone &amp; desktop wallpapers, free &mdash; plus archival prints and framed keepsakes.</p></div>
 </div>
</div></section>

<section class="band"><div class="wrap">
 <div class="keep">
  <img src="{hero_img}" alt="A framed memorial word portrait at home">
  <div>
   <h2 class="sec" style="text-align:left">More than a picture &mdash; a keepsake to keep</h2>
   <p class="serif" style="color:var(--mut);margin:0;font-size:17px">Something to hold, to hang, and to pass on.</p>
   <ul>
    <li>High-resolution digital download &mdash; no watermark</li>
    <li>Matching phone &amp; desktop wallpapers, included free</li>
    <li>Archival fine-art prints and framed keepsakes, delivered</li>
    <li>Your choice of background tone and lettering size</li>
   </ul>
   <p class="kprice">Digital keepsake <b>${_dig:.0f}</b> &nbsp;&middot;&nbsp; Framed 16&times;20 <b>${_fr:.0f}</b> &nbsp;&middot;&nbsp; Family set <b>${_fam:.0f}</b></p>
   <p class="knote">A free preview comes first &mdash; you only pay if it feels right.</p>
  </div>
 </div>
</div></section>

<section class="band"><div class="wrap closing">
 <h2>Begin a tribute</h2>
 <p>It takes only a photo and a few words. See a free preview before you decide.</p>
 <div class="cta">
  <a class="btn" href="{create}">Create a tribute</a>
  <a class="btn2" href="/redeem">Redeem a gift code</a>
 </div>
</div></section>

<footer><div class="wrap">
 <nav>{_trust_nav()}</nav>
 <div>&copy; 2026 {name}. Made with care.</div>
 <div class="op">{name} is a brand operated by Typortrait.</div>
 {_sibling_links(b['fav'])}
</div></footer>
</body></html>'''


@app.get("/")
def index(request: Request) -> Response:
    # This deployment is the studio app; Typortrait's marketing lives on a separate
    # static host. The memorial brand (Loved in Words) has NO separate host, so we
    # serve its landing page here at the root; every other brand still forwards into
    # the studio. Redemption links go straight to /redeem, bypassing this page.
    host = (request.headers.get("host", "") or "").lower()
    brand_q = (request.query_params.get("brand", "") or "").lower()
    if "lovedinwords" in host or brand_q == "lovedinwords":
        return HTMLResponse(_liw_landing_html(request))
    # Paws in Words serves its marketing landing at the root; its CTAs forward into the studio.
    if "pawsinwords" in host or brand_q == "pawsinwords":
        _paws = STATIC_DIR / "pawsinwords" / "index.html"
        if _paws.exists():
            return FileResponse(str(_paws), media_type="text/html",
                                headers={"Cache-Control": "no-cache"})
    q = request.url.query
    return RedirectResponse(url="/static/index.html" + (f"?{q}" if q else ""))


def _woven_tone(img_bytes: bytes, ink, ink_hex=None) -> bytes:
    """The Natural style's type colour. Natural renders the photograph held in the words,
    so an ink is a treatment of the photograph itself, applied before the engine sees it:
    Noir is the photo in grayscale; Sepia, Navy, Rose, Sage and Ember are a duotone from
    the palette's dark ink to its light (Lifelike's own colours, so the two styles match);
    Spectrum and Aurora colour the tone by the same top-to-bottom hue Lifelike uses; a
    custom colour tints it. "photo" (and the page's photo_* ground chips) leave it alone.
    The engine's tonal match then holds the render to THIS photo's luminance and
    saturation, so a grayscale source stays grayscale through the words. Returns PNG
    bytes; on any failure, the original bytes, so a tone can never fail a render."""
    ink = (ink or "photo").strip().lower()
    if not ink or ink.startswith("photo"):
        return img_bytes
    try:
        import cv2
        import numpy as np
        from .pipeline.tonal import _PALETTES, _GRADIENTS, _hex_to_rgb, _grad_rgb
        arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            return img_bytes
        L = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0   # H x W

        def _lum(rgb):
            return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

        def _duotone(dark_rgb, light_rgb):
            d = np.asarray(dark_rgb[::-1], np.float32)      # BGR
            l = np.asarray(light_rgb[::-1], np.float32)
            return (d[None, None, :] + (l - d)[None, None, :] * L[..., None])

        def _colorize(rgb):
            # the photo's value, the colour's hue and saturation (HSV): a tint, not a duotone
            hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).astype(np.float32)
            c = cv2.cvtColor(np.array([[rgb[::-1]]], np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
            hsv[..., 0] = float(c[0])
            hsv[..., 1] = 0.6 * float(c[1])     # a tint: at the swatch's full saturation the photo drowned (contact sheet, boy)
            return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

        if ink == "mono":
            out = cv2.cvtColor(cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
        elif ink in _PALETTES:
            a, b, _paper = _PALETTES[ink]
            ca, cb = _hex_to_rgb(a), _hex_to_rgb(b)
            dark, light = (ca, cb) if _lum(ca) <= _lum(cb) else (cb, ca)
            out = _duotone(dark, light)
        elif ink in _GRADIENTS:
            h = arr.shape[0]
            rows = np.array([_grad_rgb(_GRADIENTS[ink], y / max(1.0, h - 1.0)) for y in range(h)], np.float32)  # H x 3, RGB
            hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).astype(np.float32)
            chsv = cv2.cvtColor(np.clip(rows[:, None, ::-1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)  # H x 1 x 3
            hsv[..., 0] = chsv[:, :, 0]
            hsv[..., 1] = 0.6 * chsv[:, :, 1]   # same tint strength as a custom colour
            out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        elif ink == "custom" and ink_hex:
            out = _colorize(_hex_to_rgb(str(ink_hex)))
        else:
            return img_bytes
        ok, png = cv2.imencode(".png", np.clip(out, 0, 255).astype(np.uint8))
        return png.tobytes() if ok else img_bytes
    except Exception as e:  # noqa: BLE001 -- a tone is a treatment, never a failed portrait
        print(f"[woven-tone] {ink}: {e!r}; rendering the photo untoned", flush=True)
        return img_bytes


def _woven_finish(backdrop_choice):
    """The Woven style's last step for a human site's backdrop that is not a colour: the
    floral frames (wildflowers, roses, eucalyptus, line) and the transparent Cutout. Returns
    (finish, ground_rgb): `finish(rgb, outside_w)` encodes the file the way Displacement
    composites its own edge, and `ground_rgb` is the outer ground the render should be
    painted on first (the frame's cream, so the soft edge blends into the mat). (None, None)
    for a plain colour or no backdrop: the engine encodes as it always has."""
    import cv2
    import numpy as np
    from .pipeline.displacement import _load_floral, _FLORAL_KEYS, _FLORAL_CREAM
    bd = (backdrop_choice or "").strip().lower()
    if bd in _FLORAL_KEYS:
        def finish(rgb, outside_w):
            h, w = rgb.shape[:2]
            fl = _load_floral(bd)
            fl = (np.full((h, w, 3), _FLORAL_CREAM, np.float32) if fl is None
                  else cv2.resize(fl, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32))
            a = outside_w.astype(np.float32)[..., None] / 255.0          # 1 where the pixel is the outer ground
            out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32) * (1.0 - a) + fl * a
            ok, png = cv2.imencode(".png", np.clip(out, 0, 255).astype(np.uint8))
            if not ok:
                raise RuntimeError("PNG encode failed")
            return png.tobytes()
        _b, _g, _r = _FLORAL_CREAM
        return finish, (float(_r), float(_g), float(_b))
    if bd == "transparent":
        def finish(rgb, outside_w):
            bgra = np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (255 - outside_w).astype(np.uint8)])
            ok, png = cv2.imencode(".png", bgra)
            if not ok:
                raise RuntimeError("PNG encode failed")
            return png.tobytes()
        return finish, None
    return None, None


def _render_lock_status() -> dict:
    try:
        from .render_lock import status
        return status()
    except Exception as e:  # noqa: BLE001 -- a health field, never a failed health check
        return {"enabled": False, "error": repr(e)}


def _idle_unload_status() -> dict:
    try:
        from . import idle
        return idle.status()
    except Exception as e:  # noqa: BLE001 -- a health field, never a failed health check
        return {"enabled": False, "error": repr(e)}


@app.on_event("startup")
def _start_idle_unloader() -> None:
    """Models and caches are handed back after TYPO_IDLE_UNLOAD_S of no rendering
    (app/idle.py). The modules that hold them registered their unloaders at import;
    importing them here makes sure that happened even on a tree that has not rendered."""
    try:
        from . import idle, pet_proto  # noqa: F401  -- registers pet_isnet
        from .pipeline import matting  # noqa: F401  -- registers human_matte
        from .pet_v2 import engine  # noqa: F401  -- registers pet_glyph_caches
        idle.start()
    except Exception as e:  # noqa: BLE001
        print(f"[idle] not started: {e}")


@app.get("/health")
def health() -> JSONResponse:
    caps = probe()
    return JSONResponse(
        {
            "ok": True,
            "service": "typography-portrait-engine",
            "version": __version__,
            "capabilities": caps,
            # The Woven style is offered on the page only where this tree has switched it on
            # (TYPO_WOVEN=1 in .env), so a production tree without it never shows a card
            # that would quietly render the default style instead.
            "woven": bool(WOVEN_ENABLED),
            "render": {
                "concurrency_limit": RENDER_CONCURRENCY,
                "in_flight": _render_inflight,
                "queued": _render_waiting,
            },
            # One heavy render at a time across the box (app/render_lock.py): on/off, how
            # many of this process's renders are waiting or holding, and the longest wait.
            "heavy_lock": _render_lock_status(),
            "idle_unload": _idle_unload_status(),
        }
    )


@app.get("/health/upstream")
def health_upstream() -> JSONResponse:
    """Deep health: actually reach Stripe + Printful (cached ~60s). Kept separate
    from /health so uptime monitors can poll the fast, local check, and this one
    can be alarmed on independently. 503 if any CONFIGURED upstream is unhealthy."""
    from .upstream import check_all
    res = check_all()
    return JSONResponse(
        {
            "ok": res["ok"],
            "service": "typography-portrait-engine",
            "version": __version__,
            "upstream": res,
        },
        status_code=200 if res["ok"] else 503,
    )


@app.post("/debug/preprocess")
async def debug_preprocess(image: UploadFile = File(...)) -> JSONResponse:
    if not ENABLE_DEBUG_ENDPOINTS:   # ungated face processing -> disabled in prod
        raise HTTPException(status_code=404)
    warns = WarningCollector()
    img_bytes = await image.read()
    if not img_bytes:
        return JSONResponse({"ok": False, "error": "empty_upload"}, status_code=400)

    cfg = RenderConfig()
    try:
        img = load_and_normalize(img_bytes, cfg.work_max_dim, warns)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    # Face: MediaPipe landmarks if available, else Haar bbox fallback.
    landmarks = detect_landmarks(img, warns)
    face_bbox = None
    if landmarks is not None:
        face_bbox = landmarks.bbox
    else:
        face_bbox = haar_face_bbox(img, warns)

    sil = extract_silhouette(img, warns, face_bbox=face_bbox)
    edges = detect_edges(img, warns, cfg.canny_low, cfg.canny_high, mask=sil.mask)

    job_id = uuid.uuid4().hex[:12]
    files = render_debug_set(OUTPUTS_DIR, job_id, img, sil, edges, landmarks, face_bbox)
    file_urls = {k: f"/outputs/{v}" for k, v in files.items()}

    return JSONResponse(
        {
            "ok": True,
            "job_id": job_id,
            "working_size": {"w": img.w, "h": img.h},
            "original_size": {"w": img.orig_w, "h": img.orig_h},
            "face_detected": face_bbox is not None,
            "face_source": "mediapipe" if landmarks is not None else ("haar" if face_bbox else "none"),
            "face_bbox": [float(v) for v in face_bbox] if face_bbox else None,
            "silhouette": {
                "bbox": [int(v) for v in sil.bbox],
                "coverage": round(sil.coverage, 4),
                "confidence": round(sil.confidence, 3),
            },
            "debug_images": file_urls,
            "warnings": warns.as_list(),
        }
    )


@app.post("/debug/regions")
async def debug_regions(image: UploadFile = File(...)) -> JSONResponse:
    """Phase 3: derive region paths and render them as a stroked debug SVG/PNG."""
    if not ENABLE_DEBUG_ENDPOINTS:   # ungated face processing -> disabled in prod
        raise HTTPException(status_code=404)
    warns = WarningCollector()
    img_bytes = await image.read()
    if not img_bytes:
        return JSONResponse({"ok": False, "error": "empty_upload"}, status_code=400)

    cfg = RenderConfig()
    try:
        an = analyze_image(img_bytes, cfg, warns)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    doc = SvgDoc(width=an.img.w, height=an.img.h, background="#ffffff")
    region_summary = []
    for i, rp in enumerate(an.regions.paths):
        d = catmull_rom_to_bezier_d(rp.points, rp.closed)
        color = _REGION_COLORS.get(rp.name, "#000000")
        sw = 2.4 if rp.kind == "primary" else 1.4
        doc.add_path(f"{rp.name}_{i}", d, stroke=color, fill="none", stroke_width=sw)
        region_summary.append({"name": rp.name, "kind": rp.kind, "points": int(len(rp.points)), "closed": rp.closed})

    svg_text = doc.to_svg()
    try:
        validate_svg(svg_text)
    except (ValueError, Exception) as e:  # noqa: BLE001
        warns.error("svg", "validation_failed", str(e))
        return JSONResponse({"ok": False, "error": "svg_invalid", "detail": str(e), "warnings": warns.as_list()}, status_code=500)

    job_id = uuid.uuid4().hex[:12]
    svg_path = OUTPUTS_DIR / f"{job_id}_regions.svg"
    svg_path.write_text(svg_text, encoding="utf-8")
    png_path = OUTPUTS_DIR / f"{job_id}_regions.png"
    write_png(svg_text, png_path)

    return JSONResponse(
        {
            "ok": True,
            "job_id": job_id,
            "working_size": {"w": an.img.w, "h": an.img.h},
            "face_source": an.face_source,
            "regions": region_summary,
            "region_names": an.regions.names(),
            "svg": f"/outputs/{svg_path.name}",
            "png": f"/outputs/{png_path.name}",
            "warnings": warns.as_list(),
        }
    )


def _allowed_size_mf(face_frac):
    """Which word-size options (as min_font_px values) stay readable for a given
    subject framing. Small/fine type on a small or far face is unreadable, so the
    studio offers only sizes whose smallest tier still reads at this face size.
    Giant + Large are always offered; Medium needs a reasonably-sized face;
    Small needs a close-up. Thresholds tuned against real renders."""
    # 57 and 120 ONLY. The finer sizes were offered on the theory that a large enough face
    # carries them; tested on the fixed set they do not. 27 renders words the customer
    # cannot read, and 50, 45 and 40 are no better -- and the customer approves the PREVIEW,
    # so a size whose preview cannot be judged must not be on the menu whatever it does at
    # print resolution.
    #
    # This mattered only once the studio's word-size control actually reached the Lifelike
    # engine: before that every option rendered identically, so offering four was harmless
    # and meaningless in equal measure.
    #
    # face_frac is kept in the signature -- callers pass it -- but no longer narrows the
    # list. When a size below 57 is shown to read well, this is where it goes back.
    return [120.0, 57.0]


def _recommended_size_mf(face_frac):
    """The DEFAULT word size to pre-select for this framing. Large (57) is the
    right default for every framing actually seen in the curated example set
    (face_frac 0.32-0.70): legible, lands the likeness cleanly, avoids the
    wall-of-tiny-words look of smaller tiers.

    Below face_frac 0.25 the subject occupies little enough of the frame that
    Large's type reads as dense, near-illegible texture rather than words --
    confirmed 2026-12-06 on a synthetic far-framing test (face_frac 0.14):
    Large was unreadable, Giant read as real words, judged by eye. Giant is
    recommended there instead. The threshold is a starting point, not tuned
    against a real far-framed photo (none exists in the catalog yet) -- revisit
    once one does. Users can always step to a different size manually; both
    tiers are always offered regardless of this default."""
    allowed = _allowed_size_mf(face_frac)
    if face_frac is not None and face_frac < 0.25 and 120.0 in allowed:
        return 120.0
    return 57.0 if 57.0 in allowed else allowed[0]   # Large (always offered)


def _image_too_large(data: bytes) -> bool:
    """True if the upload's pixel count exceeds MAX_IMAGE_PIXELS. We read only the
    header dimensions (no pixel decode), so this is cheap and -- crucially -- runs
    BEFORE any OpenCV/Pillow decode, so a 200+ MP photo is rejected with a friendly
    message instead of tripping Pillow's decompression-bomb guard (whose raw error
    used to leak to users) or ballooning the worker's memory. Fails OPEN (returns
    False) if dimensions can't be read -- the byte-size cap is the backstop."""
    try:
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(data)) as im:
            w, h = im.size
        return bool(int(w) * int(h) > MAX_IMAGE_PIXELS)
    except Exception:  # noqa: BLE001
        return False


def _apply_crop(data: bytes, crop: Optional[str]) -> bytes:
    """Crop image bytes to a rectangle given as four comma-separated fractions
    'x,y,w,h' (of the whole image), re-encoded as PNG. Returns the original bytes
    on absent/invalid crop or any failure. Done server-side so the crop applies to
    every format and resolution with no client-side canvas encoding to go wrong,
    and so the stored source (and every downstream render/recompose) is cropped."""
    if not crop:
        return data
    try:
        parts = [float(v) for v in str(crop).split(",")]
        if len(parts) != 4:
            return data
        fx, fy, fw, fh = parts
        if fw <= 0.0 or fh <= 0.0:
            return data
        import cv2 as _cv2
        import numpy as _np
        arr = _cv2.imdecode(_np.frombuffer(data, _np.uint8), _cv2.IMREAD_COLOR)
        if arr is None:
            return data
        h, w = arr.shape[:2]
        x0 = max(0, min(w - 1, int(round(fx * w))))
        y0 = max(0, min(h - 1, int(round(fy * h))))
        x1 = max(x0 + 1, min(w, int(round((fx + fw) * w))))
        y1 = max(y0 + 1, min(h, int(round((fy + fh) * h))))
        sub = arr[y0:y1, x0:x1]
        if sub.size == 0:
            return data
        ok, buf = _cv2.imencode(".png", sub)
        return buf.tobytes() if ok else data
    except Exception:  # noqa: BLE001
        return data


# --- Render concurrency: keep heavy CPU work OFF the event loop --------------
# A render (MediaPipe + OpenCV + rasterize) is blocking CPU work. Running it
# directly in an `async def` handler freezes the single event loop for its whole
# duration, so every other request (even /health) stalls behind it. We offload it
# into a worker thread via asyncio.to_thread (the loop stays responsive) and cap
# concurrency with a semaphore so a burst queues instead of thrashing CPU/RAM.
# Caveat: MediaPipe inference is likely GIL-bound, so this gives responsiveness +
# partial overlap, NOT linear CPU scaling -- real parallelism needs separate
# processes (uvicorn --workers / a render queue). See DEPLOY.md.
_render_sem = asyncio.Semaphore(RENDER_CONCURRENCY)
_render_inflight = 0    # renders currently executing (holding a permit)
_render_waiting = 0     # renders queued, waiting for a permit


async def _bounded_to_thread(fn, *args, **kwargs):
    """Run a blocking CPU-bound call in a worker thread, capped by _render_sem.
    Tracks in-flight / queued counts (surfaced on /health) so saturation is
    visible during load tests -> tells you when to move to worker processes."""
    global _render_inflight, _render_waiting
    _render_waiting += 1
    try:
        await _render_sem.acquire()
    finally:
        _render_waiting -= 1
    _render_inflight += 1
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    finally:
        _render_inflight -= 1
        _render_sem.release()


# --- Admin render studio (fine-tune gallery portraits) -----------------------
# Password-gated web UI around the gallery_render pipeline: pick an item that has a
# stored base source, adjust words/ground/ink/breathe/sculpt, render a preview, then
# publish (draft -> live master + preview) with the recipe recorded onto the item.
# Auth + chrome are reused from admin_mod; renders go through _bounded_to_thread so
# they queue with customer renders instead of thrashing the single CPU.
from .config import PRIVATE_DIR, STATIC_DIR  # noqa: E402

_STUDIO_GROUNDS = ("navy", "paper", "black")
_STUDIO_INKS = (
    ("photo", "Lifelike (photo)"), ("mono", "Noir"), ("navy", "Navy"),
    ("sepia", "Sepia"), ("burgundy", "Rose"), ("forest", "Sage"), ("gold_noir", "Ember"),
)
_STUDIO_DRAFT_DIR = PRIVATE_DIR / "gallery" / "_draft"
_STUDIO_BACKUP_DIR = PRIVATE_DIR / "gallery" / "_backup"
_STUDIO_PRINT_CACHE = PRIVATE_DIR / "gallery" / "_print"


def _studio_render_png(base_bytes: bytes, words: list, ground: str, ink: str,
                       breathe: bool, graduate: bool):
    """Blocking: analyze the base image + render a displacement portrait at publish
    quality (1600px / ss2). Returns (png_bytes, warnings). Raises
    ValueError('displacement_needs_face') when the base has no detectable face."""
    from .config import RenderConfig
    from .pipeline.warnings import WarningCollector
    from .pipeline.displacement import render_displacement_portrait
    warns = WarningCollector()
    an = analyze_image(base_bytes, RenderConfig(), warns)
    png = render_displacement_portrait(
        an, words, ground=ground, out_width=1600, supersample=2,
        ink=ink, print_aspect=0.8, breathe=breathe, graduate=graduate)
    return png, warns.as_list()


def _studio_publish(item_id: str, png_bytes: bytes) -> None:
    """Promote a finished PNG to the live master + public 900px preview, backing up
    the previous master first and clearing the per-aspect print cache."""
    import io as _io
    import shutil as _shutil
    import time as _time
    from PIL import Image as _PILImage
    master_dir = PRIVATE_DIR / "gallery"
    # Public preview goes to a WRITABLE override dir (not /app/static, which is ro in
    # prod); the /static/gallery/art/<id>.png route serves this override when present.
    preview_dir = PRIVATE_DIR / "gallery" / "_preview"
    master_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    _STUDIO_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    master = master_dir / f"{item_id}.png"
    if master.exists():   # keep an undo copy of the previous live master
        _shutil.copy2(master, _STUDIO_BACKUP_DIR / f"{item_id}.{int(_time.time())}.png")
    master.write_bytes(png_bytes)
    img = _PILImage.open(_io.BytesIO(png_bytes)).convert("RGB")
    w, h = img.size
    if w > 900:
        img = img.resize((900, round(h * 900 / w)), _PILImage.LANCZOS)
    img.save(preview_dir / f"{item_id}.png", "PNG")
    if _STUDIO_PRINT_CACHE.exists():
        for f in _STUDIO_PRINT_CACHE.glob(f"{item_id}_*.png"):
            try:
                f.unlink()
            except OSError:
                pass


def _studio_form_params(item_id, words, ground, ink, breathe, sculpt):
    """Normalize + validate submitted studio params. Returns (item, words_list,
    params_dict, error_message). error_message is non-empty on any validation fail."""
    item = gallery_catalog.get(item_id)
    if not item or not gallery_catalog.base_path(item_id):
        return None, None, None, "Unknown item, or it has no stored base source to re-render."
    ground = (ground or "navy").strip()
    ink = (ink or "photo").strip()
    if ground not in _STUDIO_GROUNDS:
        return None, None, None, f"Invalid ground '{ground}'."
    if ink not in {k for k, _ in _STUDIO_INKS}:
        return None, None, None, f"Invalid ink '{ink}'."
    words_list = [w for w in (words or "").replace("\n", " ").split() if w]
    if not words_list:
        return None, None, None, "Words / scripture cannot be empty."
    params = {"words": (words or "").strip(), "ground": ground, "ink": ink,
              "breathe": bool(breathe), "sculpt": bool(sculpt)}
    return item, words_list, params, ""


@app.get("/admin/studio", response_class=HTMLResponse)
def admin_studio(admin_session: Optional[str] = Cookie(None)):
    guard = admin_mod._require_admin(admin_session)
    if guard:
        return guard
    import html as _html
    items = gallery_catalog._load_items()
    tunable = [(iid, it) for iid, it in items.items() if gallery_catalog.base_path(iid)]
    tunable.sort(key=lambda kv: (str(kv[1].get("subject", "")), str(kv[1].get("title", ""))))
    seed = {}
    opts = []
    for iid, it in tunable:
        rp = gallery_catalog.get_render_params(iid) or it.get("render_params") or {}
        seed[iid] = {
            "title": it.get("title", iid),
            "words": rp.get("words") or it.get("words") or it.get("scripture") or "",
            "ground": rp.get("ground", "navy"),
            "ink": rp.get("ink", "photo"),
            "breathe": bool(rp.get("breathe", False)),
            "sculpt": bool(rp.get("sculpt", True)),
        }
        opts.append(f'<option value="{_html.escape(iid)}">{_html.escape(str(it.get("title", iid)))}'
                    f' — {_html.escape(str(it.get("subject", "")))}</option>')
    ground_opts = "".join(f'<option value="{g}">{g.title()}</option>' for g in _STUDIO_GROUNDS)
    ink_opts = "".join(f'<option value="{k}">{_html.escape(lbl)}</option>' for k, lbl in _STUDIO_INKS)
    if not tunable:
        body = (admin_mod._admin_nav(studio_active=True)
                + "<h1>Render studio</h1><div class='msg err'>No items have a stored base "
                  "source yet (static/gallery/base/&lt;id&gt;.png). Seed one to enable tuning.</div>")
        return HTMLResponse(admin_mod._admin_chrome("Render studio", body))
    body = admin_mod._admin_nav(studio_active=True) + f"""
<h1>Render studio</h1>
<p class="muted">Re-render a gallery portrait, preview it, and publish it live. Renders take ~30s and queue behind customer renders. Only items with a stored base source appear here.</p>
<div style="display:grid;grid-template-columns:340px 1fr;gap:22px;align-items:start">
  <div class="card">
    <div class="field"><label>Portrait</label><select id="item">{''.join(opts)}</select></div>
    <div class="field"><label>Words / scripture</label><textarea id="words" rows="4" style="width:100%"></textarea></div>
    <div class="field"><label>Ground</label><select id="ground">{ground_opts}</select></div>
    <div class="field"><label>Ink</label><select id="ink">{ink_opts}</select></div>
    <div class="field"><label><input type="checkbox" id="breathe"> Breathe (sculptural depth)</label></div>
    <div class="field"><label><input type="checkbox" id="sculpt"> Sculpt body/hair/cloth</label></div>
    <button class="btn" id="prevBtn" type="button">Render preview</button>
    <button class="btn ghost" id="pubBtn" type="button" disabled>Publish to live</button>
    <p class="muted" id="note" style="margin-top:10px"></p>
  </div>
  <div class="card">
    <div id="warn"></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start">
      <figure style="margin:0">
        <img id="src" alt="source painting" style="width:100%;border-radius:10px;display:block;background:#f5f3ee">
        <figcaption class="muted" style="margin-top:6px">Source painting</figcaption>
      </figure>
      <figure style="margin:0">
        <img id="prev" alt="rendered" style="width:100%;border-radius:10px;display:block;background:#0d1b3a">
        <figcaption class="muted" id="prevcap" style="margin-top:6px">Current live render</figcaption>
      </figure>
    </div>
    <p class="muted" id="prevhint" style="margin-top:10px">The right image updates when you <b>Render preview</b>.</p>
  </div>
</div>
<script>
const SEED = {json.dumps(seed)};
const $ = id => document.getElementById(id);
let previewed = null;   // item id that currently has a fresh preview
function load(){{
  const iid = $('item').value; const s = SEED[iid] || {{}};
  $('words').value = s.words||''; $('ground').value = s.ground||'navy';
  $('ink').value = s.ink||'photo'; $('breathe').checked = !!s.breathe; $('sculpt').checked = !!s.sculpt;
  const v = Date.now();
  $('src').src = '/static/gallery/base/'+iid+'.png?v='+v;
  $('prev').src = '/static/gallery/art/'+iid+'.png?v='+v;
  $('prevcap').textContent = 'Current live render';
  $('warn').innerHTML=''; $('pubBtn').disabled=true; $('note').textContent='';
  previewed=null;
}}
function fd(){{
  const f = new FormData();
  f.append('item_id', $('item').value); f.append('words', $('words').value);
  f.append('ground', $('ground').value); f.append('ink', $('ink').value);
  if($('breathe').checked) f.append('breathe','on');
  if($('sculpt').checked) f.append('sculpt','on');
  return f;
}}
async function preview(){{
  $('prevBtn').disabled=true; $('note').textContent='Rendering… ~30s'; $('warn').innerHTML='';
  try{{
    const r = await fetch('/admin/studio/preview', {{method:'POST', body:fd()}});
    const j = await r.json();
    if(!j.ok){{ $('note').textContent=''; $('warn').innerHTML='<div class="msg err">'+(j.error||'Render failed')+'</div>'; return; }}
    $('prev').src=j.draft_url; $('prevcap').textContent='New preview — not yet published';
    if(j.warnings && j.warnings.length) $('warn').innerHTML='<div class="msg err">'+j.warnings.map(w=>w).join('<br>')+'</div>';
    previewed=$('item').value; $('pubBtn').disabled=false; $('note').textContent='Preview ready. Publish when it looks right.';
  }}catch(e){{ $('note').textContent=''; $('warn').innerHTML='<div class="msg err">'+e+'</div>'; }}
  finally{{ $('prevBtn').disabled=false; }}
}}
async function publish(){{
  if($('item').value!==previewed){{ alert('Render a preview of the current settings first.'); return; }}
  if(!confirm('Publish this render? It replaces the LIVE image for this portrait immediately.')) return;
  $('pubBtn').disabled=true; $('note').textContent='Publishing…';
  try{{
    const r = await fetch('/admin/studio/publish', {{method:'POST', body:fd()}});
    const j = await r.json();
    if(j.ok){{ $('note').innerHTML='<span style="color:#065f46">✓ Published — live now.</span>'; $('prevcap').textContent='Live'; }}
    else {{ $('note').textContent=''; $('warn').innerHTML='<div class="msg err">'+(j.error||'Publish failed')+'</div>'; $('pubBtn').disabled=false; }}
  }}catch(e){{ $('note').textContent=''; $('warn').innerHTML='<div class="msg err">'+e+'</div>'; $('pubBtn').disabled=false; }}
}}
$('item').addEventListener('change', load);
$('prevBtn').addEventListener('click', preview);
$('pubBtn').addEventListener('click', publish);
load();
</script>"""
    return HTMLResponse(admin_mod._admin_chrome("Render studio", body))


@app.post("/admin/studio/preview")
async def admin_studio_preview(admin_session: Optional[str] = Cookie(None),
                               item_id: str = Form(...), words: str = Form(""),
                               ground: str = Form("navy"), ink: str = Form("photo"),
                               breathe: str = Form(""), sculpt: str = Form("")):
    guard = admin_mod._require_admin(admin_session)
    if guard:
        return JSONResponse({"ok": False, "error": "auth"}, status_code=401)
    item, words_list, params, err = _studio_form_params(
        item_id, words, ground, ink, breathe == "on", sculpt == "on")
    if err:
        return JSONResponse({"ok": False, "error": err}, status_code=400)
    base_bytes = gallery_catalog.base_path(item_id).read_bytes()
    try:
        png, warnings = await _bounded_to_thread(
            _studio_render_png, base_bytes, words_list, params["ground"],
            params["ink"], params["breathe"], params["sculpt"])
    except ValueError as e:
        msg = ("No face detected in the base image — this portrait can't be re-rendered "
               "in Lifelike style (crop tooling comes in v2)." if "displacement_needs_face" in str(e)
               else f"Render error: {e}")
        return JSONResponse({"ok": False, "error": msg}, status_code=422)
    except Exception as e:  # noqa: BLE001 -- surface any failure as JSON, never a raw 500
        return JSONResponse({"ok": False, "error": f"Render failed: {type(e).__name__}: {e}"}, status_code=500)
    try:
        _STUDIO_DRAFT_DIR.mkdir(parents=True, exist_ok=True)
        (_STUDIO_DRAFT_DIR / f"{item_id}.png").write_bytes(png)
    except OSError as e:
        return JSONResponse({"ok": False, "error": f"Could not save draft: {e}"}, status_code=500)
    import time as _time
    # warns.as_list() yields {stage,code,message,severity} dicts; surface only the
    # real warning/error messages as plain strings (info is benign -> no red flash).
    warn_msgs = [str(w.get("message", "")) for w in warnings
                 if isinstance(w, dict) and w.get("severity") in ("warning", "error") and w.get("message")]
    return JSONResponse({"ok": True,
                         "draft_url": f"/admin/studio/draft/{item_id}.png?t={int(_time.time())}",
                         "warnings": warn_msgs})


@app.get("/admin/studio/draft/{item_id}.png")
def admin_studio_draft(item_id: str, admin_session: Optional[str] = Cookie(None)):
    guard = admin_mod._require_admin(admin_session)
    if guard:
        return guard
    if gallery_catalog.get(item_id) is None:   # only known ids -> no path traversal
        raise HTTPException(status_code=404, detail="not found")
    p = _STUDIO_DRAFT_DIR / f"{item_id}.png"
    if not p.exists():
        raise HTTPException(status_code=404, detail="no draft")
    return FileResponse(str(p), media_type="image/png",
                        headers={"Cache-Control": "no-store"})


@app.post("/admin/studio/publish")
async def admin_studio_publish(admin_session: Optional[str] = Cookie(None),
                               item_id: str = Form(...), words: str = Form(""),
                               ground: str = Form("navy"), ink: str = Form("photo"),
                               breathe: str = Form(""), sculpt: str = Form("")):
    guard = admin_mod._require_admin(admin_session)
    if guard:
        return JSONResponse({"ok": False, "error": "auth"}, status_code=401)
    item, words_list, params, err = _studio_form_params(
        item_id, words, ground, ink, breathe == "on", sculpt == "on")
    if err:
        return JSONResponse({"ok": False, "error": err}, status_code=400)
    base_bytes = gallery_catalog.base_path(item_id).read_bytes()
    try:   # re-render from the submitted params so the live master matches exactly
        png, _warns = await _bounded_to_thread(
            _studio_render_png, base_bytes, words_list, params["ground"],
            params["ink"], params["breathe"], params["sculpt"])
    except ValueError as e:
        return JSONResponse({"ok": False, "error": f"Render error: {e}"}, status_code=422)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"Render failed: {type(e).__name__}: {e}"}, status_code=500)
    try:
        _studio_publish(item_id, png)
        gallery_catalog.set_render_params(item_id, params)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"Publish failed: {type(e).__name__}: {e}"}, status_code=500)
    return JSONResponse({"ok": True})


# --- Per-photo analysis cache ------------------------------------------------
# The result screen re-renders the SAME photo many times (every swatch color,
# size, and the style-recommendation probes). Each /render used to re-run
# analyze_image -- MediaPipe face mesh + selfie segmentation, by far the most
# expensive step -- from scratch. But that analysis depends ONLY on the (cropped)
# image bytes and any manual mask, not on ink/style/size, so we cache it. The
# first render of a photo pays for MediaPipe; every later swatch/style/size render
# reuses it and skips straight to typography + rasterizing. We hand back a deep
# copy so a renderer can never mutate the cached, pristine analysis.
import copy as _copy
import hashlib as _hashlib
import threading as _threading
from collections import OrderedDict as _OrderedDict

_analysis_cache = _OrderedDict()         # key -> pristine Analysis
_analysis_lock = _threading.Lock()
_ANALYSIS_CACHE_MAX = 12                  # ~12 photos in flight; bounded memory


def _analysis_key(img_bytes: bytes, manual_mask) -> str:
    h = _hashlib.sha256(img_bytes).hexdigest()
    if manual_mask is not None:
        try:
            h += ":" + _hashlib.sha256(manual_mask.tobytes()).hexdigest()[:16]
        except Exception:  # noqa: BLE001
            h += ":mask"
    return h


def _cached_analyze(img_bytes, cfg, warns, manual_mask=None):
    """analyze_image with an LRU cache keyed on the image+mask. Returns a deep
    copy on a hit (so renderers can mutate freely). Degrades to a fresh analysis
    if cloning ever fails -- correctness never depends on the cache."""
    key = _analysis_key(img_bytes, manual_mask)
    with _analysis_lock:
        hit = _analysis_cache.get(key)
        if hit is not None:
            _analysis_cache.move_to_end(key)
    if hit is not None:
        try:
            return _copy.deepcopy(hit)
        except Exception:  # noqa: BLE001
            pass            # cached entry won't clone -> fall through to fresh
    an = analyze_image(img_bytes, cfg, warns, manual_mask=manual_mask)
    try:
        pristine = _copy.deepcopy(an)
        with _analysis_lock:
            _analysis_cache[key] = pristine
            _analysis_cache.move_to_end(key)
            while len(_analysis_cache) > _ANALYSIS_CACHE_MAX:
                _analysis_cache.popitem(last=False)
    except Exception:  # noqa: BLE001
        pass                # uncopyable -> just don't cache; still correct
    return an


# --- Privacy / biometric compliance gates -----------------------------------
# Face-mesh analysis is "biometric" (BIPA) / "special-category" (GDPR), so the
# two endpoints that touch a face (/measure, /render) must (1) refuse blocked
# regions and (2) require explicit consent BEFORE processing. See COMPLIANCE.md.
def _client_region(request: Request):
    """(country, region) upper-cased from the proxy's geo headers; '' if absent."""
    country = (request.headers.get(GEO_COUNTRY_HEADER) or "").strip().upper()
    region = (request.headers.get(GEO_REGION_HEADER) or "").strip().upper()
    return country, region


def _region_token(request: Request) -> str:
    c, r = _client_region(request)
    return "-".join(t for t in (c, r) if t)


def _blocked_region(request: Request):
    """The matched blocked-region token if this visitor is in a blocked region,
    else None. Fails OPEN (returns None) when the proxy gives no geo signal."""
    if not BLOCKED_REGIONS:
        return None
    c, r = _client_region(request)
    if not c and not r:
        return None
    candidates = {t for t in (c, r, (f"{c}-{r}" if c and r else "")) if t}
    hit = candidates & BLOCKED_REGIONS
    return next(iter(hit)) if hit else None


def _consent_given(val) -> bool:
    return (val or "").strip().lower() in ("on", "true", "1", "yes")


_GEO_BLOCK_DETAIL = ("To comply with the Illinois Biometric Information Privacy "
                     "Act (BIPA), Typortrait is not currently available to visitors "
                     "located in Illinois. We're sorry for the inconvenience.")
_BIO_CONSENT_DETAIL = ("Creating a portrait analyzes facial geometry from your photo. "
                       "Please confirm the biometric-data consent to continue.")


def _compliance_gate(request: Request, biometric_consent: str):
    """Shared gate for the face-processing endpoints. Returns a JSONResponse to
    short-circuit (geo-block 451 or consent-required 400), or None to allow."""
    blocked = _blocked_region(request)
    if blocked:
        return JSONResponse({"ok": False, "error": "region_unavailable",
                             "detail": _GEO_BLOCK_DETAIL}, status_code=451)
    if not _consent_given(biometric_consent):
        return JSONResponse({"ok": False, "error": "biometric_consent_required",
                             "detail": _BIO_CONSENT_DETAIL}, status_code=400)
    return None


@app.post("/measure")
async def measure(request: Request, image: UploadFile = File(...), crop: Optional[str] = Form(None),
                  biometric_consent: str = Form("")) -> JSONResponse:
    """Lightweight pre-render check: detect the subject's face and return its
    width as a fraction of the photo, plus the word sizes that stay readable for
    that framing. The studio calls this on upload so it can gray out size options
    (e.g. Small) that would produce unreadable type for a far/small subject."""
    gate = _compliance_gate(request, biometric_consent)
    if gate is not None:
        return gate
    data = await image.read()
    if not data:
        return JSONResponse({"ok": False, "error": "empty_upload"}, status_code=400)
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "file_too_large"}, status_code=413)
    # Surface the too-large case at upload (not after Create) so the user learns early.
    if _image_too_large(data):
        return JSONResponse({"ok": False, "error": "image_too_large"}, status_code=413)
    data = _apply_crop(data, crop)         # size-gate on the cropped framing when a crop is set
    warns = WarningCollector()
    try:
        from .pipeline.preprocess import load_and_normalize
        from .pipeline.landmarks import detect_faces, haar_face_bbox
        cfg = RenderConfig()
        img = load_and_normalize(data, cfg.work_max_dim, warns)
        faces = detect_faces(img, warns)
        bbox = faces[0].bbox if faces else haar_face_bbox(img, warns)
        w = float(img.gray.shape[1]) or 1.0
        h = float(img.gray.shape[0]) or 1.0
        face_frac = round(float(bbox[2]) / w, 4) if bbox else None
        # Face box as fractions of the photo (resolution-independent) so the studio
        # can open the crop editor framed on the subject -- useful when the upload
        # is a photo OF a framed picture and the person fills only part of it.
        face_box = ([round(float(bbox[0]) / w, 4), round(float(bbox[1]) / h, 4),
                     round(float(bbox[2]) / w, 4), round(float(bbox[3]) / h, 4)]
                    if bbox else None)
        n_faces = len(faces)            # 0/1 via haar fallback; >=2 only when MediaPipe sees a group
        # Union bounding box of ALL detected faces (fractions), so the crop editor can
        # auto-frame a WIDE / group photo to include EVERYONE -- not just the primary
        # face, whose 4:5 box would crop the others out. Falls back to the single face
        # box when only one (or none) is found.
        if faces:
            _ux0 = min(float(f.bbox[0]) for f in faces)
            _uy0 = min(float(f.bbox[1]) for f in faces)
            _ux1 = max(float(f.bbox[0]) + float(f.bbox[2]) for f in faces)
            _uy1 = max(float(f.bbox[1]) + float(f.bbox[3]) for f in faces)
            faces_box = [round(_ux0 / w, 4), round(_uy0 / h, 4),
                         round((_ux1 - _ux0) / w, 4), round((_uy1 - _uy0) / h, 4)]
        else:
            faces_box = face_box
    except Exception as e:  # noqa: BLE001
        # On any failure, allow all sizes (the renderer's floor still protects).
        return JSONResponse({"ok": True, "face_frac": None, "faces": 0, "face_box": None,
                             "faces_box": None,
                             "sizes": _allowed_size_mf(None), "default": _recommended_size_mf(None)})
    return JSONResponse({"ok": True, "face_frac": face_frac, "faces": n_faces, "face_box": face_box,
                         "faces_box": faces_box,
                         "sizes": _allowed_size_mf(face_frac), "default": _recommended_size_mf(face_frac)})


@app.post("/suggest-words")
async def suggest_words_endpoint(
    request: Request,
    story: str = Form(""),
    nickname: str = Form(""),
    role: str = Form(""),
    sayings: str = Form(""),
    three_words: str = Form(""),
    hobby: str = Form(""),
    known: str = Form(""),
    legacy: str = Form(""),
) -> JSONResponse:
    """Memorial 'Share their story' step: take a pasted tribute/obituary and/or the
    optional structured details (nickname, sayings, three words, hobby) and return
    suggested portrait words. Convenience only -- fails soft to an empty list (no key
    / API error / empty input), so the studio falls back to manual entry and the flow
    never blocks on it. Only the words are returned, never the story or details. See
    suggest.py for the (billed) OpenAI call and caching."""
    text = (story or "").strip()
    details = {
        "nickname": (nickname or "").strip(),
        "role": (role or "").strip(),
        "sayings": (sayings or "").strip(),
        "three_words": (three_words or "").strip(),
        "hobby": (hobby or "").strip(),
        "known": (known or "").strip(),
        "legacy": (legacy or "").strip(),
    }
    if not text and not any(details.values()):
        return JSONResponse({"ok": True, "words": []})
    if not suggest.enabled():
        return JSONResponse({"ok": True, "words": [], "available": False})
    words = await asyncio.to_thread(suggest.suggest_words, text, details)
    return JSONResponse({"ok": True, "words": words, "available": True})


@app.get("/suggest-words/enabled")
def suggest_words_enabled() -> JSONResponse:
    """Whether word suggestion is configured on THIS tree (i.e. a key is set).
    The studio asks before it offers the control: a tree without a key can never
    suggest, so the button, its explanation and the sample tribute that depends on
    it are removed rather than left to fail on a click. Cheap, no upstream call."""
    return JSONResponse({"ok": True, "available": bool(suggest.enabled())})


@app.get("/loupe/{job}")
def loupe_crop(job: str, cx: float = 0.5, cy: float = 0.5, brand: str = ""):
    """A TRUE 1:1 crop of the delivered file, watermarked, for "view up close".

    The whole-frame loupe cannot answer the question it invites. Measured with
    ops/preview-fidelity.sh: a typical glyph is 4.0px in the on-screen preview, 6.1px in
    the 2000px loupe and 11.0px in the delivered 3600px file. Everything under ~10px reads
    as texture, so a customer clicking "view up close" and zooming was shown a 6px mark
    enlarged -- blur, at the moment they are deciding whether the words are really there.
    Raising the loupe's width does not fix it: 3000px only reaches 9.2px. Nothing short of
    delivered resolution shows a letterform, which is why this crops the delivered file
    itself rather than rendering a bigger preview.

    Cost is one composition per job, cached by _ensure_clean_png -- the same work the
    download does, moved to the moment the customer asked to wait. A buyer pays it once
    either way and gets an instant download afterwards.

    Only ever returns a small WATERMARKED crop. The clean file never leaves /download."""
    if not _JOB_RE.match((job or "").strip().lower()):
        raise HTTPException(status_code=404)
    clean = _ensure_clean_png(job)
    if clean is None or not clean.exists():
        raise HTTPException(status_code=404)
    try:
        import io as _io
        from PIL import Image as _PI
        im = _PI.open(clean).convert("RGB")
        W, H = im.size
        # A window sized so the crop arrives at ~1:1 on a normal screen: big enough to show
        # several words in context, small enough that it is never a usable substitute for
        # the paid file (it is a fraction of the frame, and watermarked).
        win = max(320, min(1400, int(round(min(W, H) * 0.30))))
        cx = min(max(float(cx), 0.0), 1.0); cy = min(max(float(cy), 0.0), 1.0)
        x = int(round(cx * W - win / 2)); y = int(round(cy * H - win / 2))
        x = max(0, min(x, W - win)); y = max(0, min(y, H - win))
        buf = _io.BytesIO()
        im.crop((x, y, x + win, y + win)).save(buf, format="PNG")
        out = buf.getvalue()
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))
    try:
        from .pipeline.watermark import add_watermark
        out = add_watermark(out, brand=brand)
    except Exception:  # noqa: BLE001 -- a crop must never be served unmarked
        raise HTTPException(status_code=500, detail="watermark_failed")
    return Response(content=out, media_type="image/png",
                    headers={"Cache-Control": "private, max-age=600"})


@app.get("/mask/{job}")
def auto_mask(job: str):
    """Return the AUTOMATIC background mask (PNG, white = subject) for a stored
    job, so the manual background editor can open pre-loaded with the auto cutout
    to refine. Computed from the stored (cropped) source; consent/geo were already
    cleared when the job was created."""
    if not _JOB_RE.match((job or "").strip().lower()):
        raise HTTPException(status_code=404)
    src = PRIVATE_DIR / f"{job}.src"
    if not src.exists():
        raise HTTPException(status_code=404)
    # Resume from the user's last saved manual mask if there is one, so re-opening
    # the editor continues their edit instead of resetting to the auto cutout.
    bgm = PRIVATE_DIR / f"{job}.bgmask.png"
    if bgm.exists():
        return Response(content=bgm.read_bytes(), media_type="image/png")
    try:
        import cv2
        from .pipeline.preprocess import load_and_normalize
        from .pipeline.landmarks import detect_faces, haar_face_bbox
        from .pipeline.silhouette import extract_silhouette
        warns = WarningCollector()
        img = load_and_normalize(src.read_bytes(), RenderConfig().work_max_dim, warns)
        faces = detect_faces(img, warns)
        fbox = faces[0].bbox if faces else haar_face_bbox(img, warns)
        sil = extract_silhouette(img, warns, face_bbox=fbox)
        ok_enc, buf = cv2.imencode(".png", sil.mask)
        if not ok_enc:
            raise HTTPException(status_code=500, detail="encode_failed")
        return Response(content=buf.tobytes(), media_type="image/png")
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))


# Inks the displacement (Lifelike) engine can SCULPT: "photo" (per-pixel color),
# the tinted sculpt palette, and a user-picked "custom" hex (draped as a light tint).
# Custom ink is RETIRED for new renders: a picked hex falls through to the legacy flat
# single-ink sculpt, which renders visibly worse than the photo/mono branch. "custom"
# stays in the tuple below on purpose -- download rebuilds of already-paid orders must
# still validate and reproduce exactly what the customer bought. New renders are
# coerced to "photo" at intake instead. Set True to restore the option.
ALLOW_CUSTOM_INK = False
# Mosaic/Passage on any of these routes through the sculpt renderer so every ink is
# sculpted, not flat. Gradients (spectrum/aurora) don't drape over the form and are
# deliberately excluded -- they stay on the layered renderer.
_DISP_SCULPT_INKS = frozenset({
    "photo", "mono", "navy", "sepia", "burgundy", "forest", "gold_noir", "custom",
})

# Pet typography size. Was three fixed buttons (small/medium/large); the render engine itself
# has always taken a plain float, so the buttons were a frontend restriction, not a backend
# one -- replaced with a continuous slider sending that float directly. The three labels are
# kept resolvable here for backward compatibility: an OLD stored order recipe (see the
# /render and download handlers below) may still carry a bare "small"/"medium"/"large" string
# from before the slider existed, and that must keep resolving to the exact same number it
# always did, indefinitely.
_PET_TYPE_SCALES = {"small": 0.30, "medium": 0.42, "large": 0.56}
_PET_TYPE_SCALE_MIN, _PET_TYPE_SCALE_MAX = 0.20, 0.65   # generous clamp beyond the slider's own
                                                          # 0.30-0.56 UI range, so a stray value
                                                          # (a hand-crafted request, a future UI
                                                          # bug) can never reach the render engine
                                                          # un-clamped.


def _resolve_pet_type_scale(raw):
    """A legacy label (small/medium/large) or a numeric string (the slider) -> a safely
    clamped float. Never raises -- an unparseable value quietly resolves to "small" rather
    than 500ing a render or a download."""
    s = (str(raw) if raw is not None else "small").strip().lower()
    if s in _PET_TYPE_SCALES:
        return _PET_TYPE_SCALES[s]
    try:
        return min(_PET_TYPE_SCALE_MAX, max(_PET_TYPE_SCALE_MIN, float(s)))
    except ValueError:
        return _PET_TYPE_SCALES["small"]


@app.post("/render")
async def render(
    request: Request,
    image: UploadFile = File(...),
    words: Optional[str] = Form(None),
    words_json: Optional[str] = Form(None),
    min_font_px: Optional[float] = Form(None),
    uppercase: bool = Form(True),
    background_hex: Optional[str] = Form(None),
    foreground_hex: Optional[str] = Form(None),
    ink: str = Form("navy"),
    ink_hex: Optional[str] = Form(None),   # for ink="custom": the user-picked color
    style: str = Form("mosaic"),
    message: Optional[str] = Form(None),
    flow: Optional[str] = Form(None),   # displacement only: stream the text as a MESSAGE
                                        # (in order, looping) instead of a weighted word list
    loupe: Optional[str] = Form(None),  # "view up close": render the WATERMARKED preview at
                                        # the higher LOUPE_PNG_WIDTH cap so the close-up reads
                                        # crisply. Still watermarked -- not the paid asset.
    poster: bool = Form(False),
    title: Optional[str] = Form(None),
    caption: Optional[str] = Form(None),
    png_width: int = Form(2000),
    render_w: int = Form(2600),
    remove_bg: bool = Form(True),
    light: bool = Form(False),
    ground: str = Form("navy"),
    backdrop: Optional[str] = Form(None),   # "match your space" background color (displacement)
    ref: str = Form(""),
    brand: str = Form(""),
    crop: Optional[str] = Form(None),
    biometric_consent: str = Form(""),
    mask: Optional[str] = Form(None),
    aspect: float = Form(0.8),          # output width/height: 0.8 portrait (4:5) | 1.0 square | 1.25 landscape
    sunglasses: str = Form(""),         # "1"/"true" => subject wears sunglasses: render opaque lenses (no fabricated eyes)
    sunglass_faces: str = Form(""),     # PER-SUBJECT: comma-separated left-to-right face indices the user marked
    pet: str = Form(""),                # "1"/"true" => Paws in Words: render via the landmark-free PET engine
    pet_type: str = Form(""),           # PET typography size: small | medium | large (finer -> bolder)
) -> JSONResponse:
    """Render a typographic portrait: validated SVG + PNG from approved words."""
    warns = WarningCollector()
    gate = _compliance_gate(request, biometric_consent)   # geo-block + biometric consent BEFORE any face processing
    if gate is not None:
        return gate
    # Output aspect (width/height): portrait 4:5=0.8 (default), square 1.0, landscape 5:4=1.25.
    # Clamped so a bad value can't produce a degenerate canvas; stored in the recipe so
    # the paid/digital download recomposes at the SAME shape the buyer previewed.
    try:
        aspect_choice = float(aspect)
    except (TypeError, ValueError):
        aspect_choice = 0.8
    aspect_choice = min(2.0, max(0.5, aspect_choice))
    sunglasses_on = str(sunglasses or "").strip().lower() in ("1", "true", "yes", "on")  # manual opaque-lens flag
    # Per-subject sunglasses: parse the left-to-right face indices the user tapped. None => not
    # provided (fall back to the global flag / heuristic); a list (possibly empty) => authoritative.
    sunglass_faces_sel = None
    _sgf_raw = (sunglass_faces or "").strip()
    if _sgf_raw:
        try:
            sunglass_faces_sel = sorted({int(x) for x in _sgf_raw.split(",") if x.strip() != "" and int(x) >= 0})
        except ValueError:
            sunglass_faces_sel = None
    # Paws in Words: route to the landmark-free pet engine (no face mesh). The human path is
    # byte-identical when pet_on is False, so the live brands are unaffected.
    pet_on = str(pet or "").strip().lower() in ("1", "true", "yes", "on")
    # Woven (staging experiment): the pet engine pointed at a person. Only when the request
    # asks for it AND the tree's .env switches it on (TYPO_WOVEN=1); production trees do not.
    woven_on = (str(style or "").strip().lower() == "woven") and WOVEN_ENABLED and not pet_on
    _PET_GROUNDS = ("dark", "mid", "charcoal", "paper", "slate", "photo")   # photo: the source's own background colour (v2)
    pet_ground_sel = (ground or "dark").strip().lower()
    if pet_ground_sel not in _PET_GROUNDS:
        pet_ground_sel = "dark"
    # PET typography size -> tier scale (<1 = finer type). Small adds fine detail; Large
    # reads bold and graphic. A continuous slider now (see _resolve_pet_type_scale); the raw
    # value is stored in the recipe as pet_type_scale so the paid download matches the preview
    # exactly, rather than snapping to whichever of 3 labels it's nearest to.
    pet_type_scale = _resolve_pet_type_scale(pet_type)
    ref_clean = re.sub(r"[^A-Za-z0-9_-]", "", ref or "")[:40]     # referral/source tag (persists)
    brand_clean = re.sub(r"[^A-Za-z0-9_-]", "", brand or "")[:40]  # ACTIVE brand skin (gates brand UX)
    img_bytes = await image.read()
    if not img_bytes:
        return JSONResponse({"ok": False, "error": "empty_upload"}, status_code=400)
    if len(img_bytes) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            {"ok": False, "error": "file_too_large",
             "detail": "That image is too large — please use one under 25 MB."},
            status_code=413,
        )
    # Reject extreme pixel counts BEFORE any decode (a small file can still be a
    # 200+ MP photo). Friendly message; the frontend maps the code too.
    if _image_too_large(img_bytes):
        return JSONResponse(
            {"ok": False, "error": "image_too_large",
             "detail": (f"This photo is very large (over {MAX_IMAGE_MP} megapixels) and can’t be "
                        "processed. Please use a smaller copy — on a phone, take a screenshot of "
                        "the photo and upload that; on a computer, resize or export it smaller.")},
            status_code=413,
        )
    # Crop to the studio's framing BEFORE anything else, so the stored source and
    # every downstream render/recompose use the cropped image (no client encoding).
    img_bytes = _apply_crop(img_bytes, crop)

    word_list = _parse_words(words, words_json)
    if not word_list:
        return JSONResponse({"ok": False, "error": "no_words"}, status_code=400)

    # Content moderation: the words/message/title/caption become the portrait, so
    # block hate / sexual / harassing text before rendering. Fails OPEN (allows)
    # when unconfigured or unavailable -- Terms + attestation are the backstop.
    mod_text = " ".join(t for t in (" ".join(word_list), message, title, caption) if t).strip()
    mod = await asyncio.to_thread(moderation.check_text, mod_text)
    if mod.get("flagged"):
        return JSONResponse(
            {"ok": False, "error": "content_flagged",
             "detail": "Your words include content that violates our Terms (hate, explicit, or "
                       "harassing content). Please revise them and try again."},
            status_code=422)

    cfg = RenderConfig()
    # CLAMPED to the sizes the studio actually offers (57..120): below 57 the words stop
    # being readable -- checked at 50, 45, 40 and 27 on the fixed set (see _allowed_size_mf)
    # -- yet nothing below this line enforced that floor for the Words/mosaic engine itself,
    # only for the displacement engine's derived _disp_ws ratio a few lines down. Any caller
    # that posts (or, via the RenderConfig dataclass default, silently falls back to) a
    # min_font_px under 57 -- the Message/Letter flow posts 20 -- rendered an unreadable
    # portrait that the paid download then faithfully reproduced. Clamping here, the one
    # place every render path funnels through, means no path can select an unreadable size.
    cfg.min_font_px = min(120.0, max(57.0, float(min_font_px))) if min_font_px is not None else 57.0
    # Word size for the DISPLACEMENT engine, which has no per-word minimum and so ignores
    # min_font_px entirely -- the reason the studio's Small/Medium/Large buttons did nothing
    # on the Lifelike style. Carried as a ratio against the studio default of 57.
    #
    # Derived from the raw min_font_px parameter rather than cfg.min_font_px (now clamped
    # above) so a caller that sends no size still gets exactly 1.0, not 57/57 by coincidence.
    _disp_ws = (float(min_font_px) / 57.0) if min_font_px is not None else 1.0
    _disp_ws = min(max(_disp_ws, 1.0), 120.0 / 57.0)
    if background_hex:
        cfg.background_hex = background_hex
    if foreground_hex:
        cfg.foreground_hex = foreground_hex
    try:
        cfg.validate()
    except ValueError as e:
        return JSONResponse({"ok": False, "error": "bad_config", "detail": str(e)}, status_code=400)

    # Manual background mask (optional): a user-painted cutout that overrides auto
    # segmentation. A malformed mask just falls back to automatic.
    manual_mask_arr = None
    if mask:
        try:
            import base64
            import cv2
            import numpy as _np
            _b64 = mask.split(",", 1)[1] if "," in mask else mask
            _arr = cv2.imdecode(_np.frombuffer(base64.b64decode(_b64), _np.uint8), cv2.IMREAD_GRAYSCALE)
            if _arr is not None and _arr.size:
                manual_mask_arr = _arr
        except Exception:  # noqa: BLE001
            manual_mask_arr = None
    if pet_on or woven_on:
        # Pet engine is landmark-free (its own U2-Net matte) -- no face analyze, and the
        # human-face quality gate ("we couldn't find a face") must NOT run on an animal.
        # Woven reads the face itself, inside the engine.
        an = None
    else:
        try:
            an = await _bounded_to_thread(_cached_analyze, img_bytes, cfg, warns, manual_mask=manual_mask_arr)
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e), "warnings": warns.as_list()}, status_code=400)

        # Input-quality gate: give actionable feedback instead of a silently bad
        # portrait when the photo isn't a usable single head-and-shoulders shot.
        gate = assess_portrait_input(an)
        for issue in gate:
            (warns.error if issue.severity == "error" else warns.warn)("input", issue.code, issue.message)
        blocking = [i for i in gate if i.severity == "error"]
        if blocking:
            return JSONResponse(
                {"ok": False, "error": "unsuitable_image", "detail": blocking[0].message,
                 "warnings": warns.as_list()},
                status_code=422,
            )

    from .pipeline.tonal import _PALETTES, _GRADIENTS, render_layered_png, custom_poster, lifelike_route_on
    # "custom" = a user-picked color (a (ground, ink) poster pair built from the
    # hex). Only the layered Words/Message renderer honors it; everything else
    # falls back. Invalid/absent hex -> not custom.
    # The Custom chip is gone from the studio; this catches a cached page or a
    # replayed/hand-made POST so no NEW render can reach the flat sculpt path.
    if ink == "custom" and not ALLOW_CUSTOM_INK:
        ink, ink_hex = "photo", None
    custom_tuple = custom_poster(ink_hex) if (ink == "custom" and ink_hex) else None
    if ink in _PALETTES or ink in _GRADIENTS or ink in ("photo", "photo_paper"):
        ink_choice = ink
    elif custom_tuple:
        ink_choice = "custom"
    else:
        ink_choice = "navy"
    # User-facing styles: "displacement" = type-follows-the-form portrait (its own
    # raster renderer + ground choice); "message" = poster rows; anything else =
    # "words" (the scattered mosaic). Words/Passage share the layered renderer.
    # A "woven" request where the switch is off renders as the brand's own style, Displacement.
    is_displacement = (style == "displacement") or (str(style or "").strip().lower() == "woven" and not woven_on)
    disp_flow = is_displacement and str(flow or "").strip().lower() in ("1", "true", "yes", "on")
    ground_choice = ground if ground in ("paper", "navy", "black") else "navy"
    # "Match your space" backdrop: recolors ONLY the segmented background behind the
    # subject (a named wall color), leaving the Lifelike sculpt untouched. Displacement
    # only; unknown/blank => None => legacy background behavior.
    # Solid "match your space" walls + the floral FRAMES (wildflowers/roses/eucalyptus/line).
    # A floral key routes the render through the Paper-sculpt + watercolor-mat path (the
    # pipeline forces the Paper ground when it sees a floral backdrop); stored + replayed on
    # the paid recompose like any other backdrop.
    _BACKDROP_KEYS = ("studio", "gray", "ivory", "sand", "slate", "sage", "blush", "transparent",
                      "wildflowers", "roses", "eucalyptus", "line")
    backdrop_choice = (backdrop or "").strip().lower() or None
    if backdrop_choice not in _BACKDROP_KEYS:
        backdrop_choice = None
    style_choice = "displacement" if is_displacement else (
        "message" if style in ("message", "poster", "story") else "words")
    # Photographic Mosaic/Passage: when enabled, the Words (mosaic) and Message
    # (passage) styles render through the Lifelike (displacement) engine instead of
    # the dark layered renderer -- same photographic, form-following SCULPT, fed the
    # mosaic words / the passage message. flow=True for Passage streams the message in
    # written order (a sculpted letter); Mosaic stays a word list. Gated by
    # TYPO_LAYERED_PHOTO.
    #
    # Every ink the studio offers must sculpt, not just Original -- a flat, un-sculpted
    # passage on Noir/Sepia/Navy/Custom read as broken next to Original's sculpt. The
    # displacement engine renders "photo" (per-pixel color), the tinted sculpt palette
    # (mono/navy/sepia/burgundy/forest/gold_noir), and a "custom" hex (draped as a light
    # tint), so route all of them. Only the loud gradients (spectrum/aurora) can't drape
    # over the form -- they stay on the layered renderer.
    disp_route = (not is_displacement and style_choice in ("words", "message")
                  and ink_choice in _DISP_SCULPT_INKS and lifelike_route_on())
    disp_flow_eff = disp_flow if is_displacement else (style_choice == "message")
    if woven_on:                    # decided beside pet_on above; it is its own style, not a sculpt route
        style_choice = "woven"
        disp_route = False
    # Same Lifelike RENDERING for all three styles; only the TYPOGRAPHY differs:
    #   Lifelike -> importance-weighted words (env WORD_VARIETY, name/leading words repeat)
    #   Mosaic   -> a varied word-cloud: flat frequency (variety=1) so every word shows,
    #               not name-dominated -- the "cloud" reading, distinct from Lifelike
    #   Passage  -> the message streamed in written order (flow, set above)
    disp_variety_eff = 1.0 if (disp_route and style_choice == "words") else WORD_VARIETY
    render_w_eff = max(700, min(3000, int(render_w)))
    is_thumb = int(png_width) < 600         # small png_width => a swatch chip render
    if style_choice == "message":
        text = (message or "").strip() or " ".join(word_list)
    else:
        text = " ".join(word_list) or (message or "").strip()

    try:
        # "View up close" loupe renders at a higher (still watermarked) cap so the close-up
        # is crisp; every other preview stays web-light at PREVIEW_PNG_WIDTH.
        _is_loupe = str(loupe or "").strip().lower() in ("1", "true", "yes", "on")
        _preview_cap = LOUPE_PNG_WIDTH if _is_loupe else PREVIEW_PNG_WIDTH
        # Ops escape (TYPO_OPS_PREVIEW_PX, 0 = off and off everywhere but staging). Without
        # it no tool that talks to this endpoint can render at delivered size, so engine
        # work is judged on a quarter of the pixels the customer gets. Still watermarked.
        if OPS_PREVIEW_MAX_PX > 0:
            _preview_cap = max(_preview_cap, OPS_PREVIEW_MAX_PX)
        preview_w = min(int(png_width), _preview_cap)
        if pet_on:
            # PET engine: landmark-free (U2-Net matte + saliency drape + photographic eyes).
            # Skips the whole face pipeline; `an` above is unused for pets.
            from .pet_proto import render_pet_portrait_dispatch as render_pet_portrait
            # First preview renders sharper (higher floor) so the initial view isn't soft --
            # the loupe/paid pass still goes higher. Floor 1050 (was 700), cap 1600 (was 1500).
            # print_aspect MUST match the paid render (see /download, which passes
            # print_aspect=aspect). It was None here, so the preview kept the source's
            # own proportions while the purchased file was composed on a 4:5 gallery
            # canvas -- the buyer approved one framing and received another.
            # What the v2 engine saw in the photo -- no cat or dog, a face it could not read --
            # goes to the customer as a gentle note under the preview (stage "input", the same
            # channel as the low-resolution note on the human brands).
            _pet_notes = []
            png_bytes = await _bounded_to_thread(
                render_pet_portrait, img_bytes, text, pet_ground_sel,
                int(min(1600, max(1050, preview_w))), aspect, pet_type_scale, notices=_pet_notes)
            for _n in _pet_notes:
                warns.warn("input", _n["code"], _n["message"])
            runs, ground_hex, mask_svg = [], None, None
        elif woven_on:
            # Woven (staging experiment): the pet engine with the person as its subject. The
            # face mesh steers the lanes; the customer's words and print shape as for any
            # style; Gallery Dark ground; the pet slider's Small.
            from .pet_v2.engine import render_pet_portrait_v2   # v2 only: the first engine has no idea of a person
            _woven_notes = []
            # The page's own ground, so a Woven render can be compared with Displacement like
            # for like: paper stays paper, navy is the gallery dark, black the charcoal.
            _woven_ground = {"paper": "paper", "navy": "dark", "black": "charcoal"}.get(ground_choice, "dark")
            # The backdrop chips (Studio, Sand, ...) are what the human brands show; a chosen
            # one is the ground, as an explicit colour from Displacement's own table. Cutout
            # and the florals have no colour, so they fall back to the ink ground.
            from .pipeline.displacement import BACKDROPS as _BD
            _woven_rgb = None
            if backdrop_choice in _BD:
                _b, _g, _r = _BD[backdrop_choice]
                _woven_rgb = (float(_r), float(_g), float(_b))
            # The florals and the Cutout are not colours: they are a last step over the
            # finished render, the way Displacement applies them (_woven_finish).
            _woven_fin, _woven_fin_rgb = _woven_finish(backdrop_choice)
            if _woven_fin_rgb is not None:
                _woven_rgb = _woven_fin_rgb
            # The page's style-tile probe (render_w <= 800, the same request the other tiles
            # make) gets a 700px thumbnail capped at 700px, a few seconds behind the box lock,
            # so the Natural tile shows the customer's own face like the others. Anything
            # else is a preview-class render, 1050-1600.
            _woven_thumb = int(render_w) <= 800
            # The type colour tones the photograph itself (Noir is the photo in grayscale);
            # a toned photo is a different photo to the engine's cache, so each ink is its
            # own render, as it is for Lifelike.
            _woven_src = _woven_tone(img_bytes, ink, ink_hex if ink == "custom" else None)
            png_bytes = await _bounded_to_thread(
                render_pet_portrait_v2, _woven_src, text, _woven_ground,
                700 if _woven_thumb else int(min(1600, max(1050, preview_w))), aspect, 0.30,
                notices=_woven_notes, subject="human", ground_override=_woven_rgb, finish=_woven_fin,
                max_px=(700 if _woven_thumb else None))
            for _n in _woven_notes:
                warns.warn("input", _n["code"], _n["message"])
            runs, ground_hex, mask_svg = [], None, None
        elif is_displacement or disp_route:
            from .pipeline.displacement import render_displacement_portrait
            # Routed Mosaic/Passage: source the words from `text` exactly as the paid
            # download does (text.split()), so preview and paid file never diverge --
            # for Passage that's the message words, for Mosaic the mosaic words.
            disp_words = text.split() if disp_route else (word_list or text.split())
            # The Sculpt renderer works at supersample x the ANALYSIS resolution
            # (independent of out_width): 5 full-canvas text layers + a warp. At
            # SS=2 that's ~2048px and ~20s. This endpoint only ever produces the
            # on-screen PREVIEW (the paid file is recomposed separately), so use
            # SS=1 for previews/thumbnails -- ~4x fewer pixels, the big memorial win.
            disp_ss = 1 if int(png_width) < 1200 else 2
            png_bytes = await _bounded_to_thread(
                render_displacement_portrait, an, disp_words, ground=ground_choice,
                out_width=max(320, preview_w), supersample=disp_ss, flow=disp_flow_eff,
                uppercase=uppercase, ink=("photo" if ink_choice == "photo_paper" else ink_choice),
                ink_hex=(ink_hex if ink_choice == "custom" else None),   # custom color -> a light sculpt tint
                # Phase-1 realism 'breathe' pass (env kill-switch STUDIO_BREATHE). MUST match
                # the paid render in _ensure_clean_png below, or the preview would misrepresent it.
                breathe=STUDIO_BREATHE,
                # Word-variety dial: per-style (Mosaic flattens to a varied cloud). MUST
                # match the paid render in _ensure_clean_png or the preview misrepresents it.
                variety=disp_variety_eff, print_aspect=aspect_choice, backdrop=backdrop_choice,
                # Word size. This engine ignores min_font_px (it has no per-word minimum), so
                # the studio's Small/Medium/Large buttons did nothing on the Lifelike style --
                # the primary style. Carried as a ratio against the studio default of 57, so
                # 57 reproduces every render made before this. MUST match the paid render in
                # _ensure_clean_png, or the buyer approves one word size and receives another.
                word_scale=_disp_ws,
                sunglasses=sunglasses_on, sunglass_faces=sunglass_faces_sel)
            runs, ground_hex, mask_svg = [], None, None
        else:
            png_bytes, runs, ground_hex, mask_svg = await _bounded_to_thread(
                render_layered_png, an, text, style_choice, cfg, warns,
                ink=ink_choice, remove_bg=remove_bg, light=light,
                out_width=max(320, preview_w), render_w=render_w_eff, uppercase=uppercase,
                custom=custom_tuple, print_aspect=aspect_choice, sunglasses=sunglasses_on,
                backdrop=backdrop_choice)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e), "warnings": warns.as_list()}, status_code=400)
    except Exception as e:  # noqa: BLE001
        warns.error("render", "render_failed", str(e))
        return JSONResponse({"ok": False, "error": "render_failed", "detail": str(e), "warnings": warns.as_list()}, status_code=500)

    # Fail loud, never silent: the layered (Words/Message) renderer rasterizes
    # SVG, and a cairosvg->resvg fallback quietly drops tonal modulation. Surface
    # it as a warning everywhere; in production set TYPO_REQUIRE_CAIROSVG to make
    # it a hard block so a degraded portrait can never reach a paying customer.
    if not (is_displacement or disp_route):
        import os
        from .pipeline.raster import cairosvg_available
        if not cairosvg_available():
            msg = ("Rasterizer is in DEGRADED mode (resvg fallback; cairosvg "
                   "unavailable) -- tonal modulation may be dropped.")
            require = (os.getenv("TYPO_REQUIRE_CAIROSVG") or "").strip().lower() in ("1", "true", "yes", "on")
            (warns.error if require else warns.warn)("raster", "degraded_rasterizer", msg)

    if warns.has_errors() or not png_bytes:
        return JSONResponse({"ok": False, "error": "render_incomplete", "warnings": warns.as_list()}, status_code=422)

    job_id = uuid.uuid4().hex[:12]
    preview_path = OUTPUTS_DIR / f"{job_id}_preview.png"
    # A visitor in a valid redemption session has already paid (off-platform, via a
    # partner/gift code), so their preview should be clean -- no watermark to nag a
    # buyer who's already entitled to the full-resolution file.
    in_redeem = False
    try:
        if REDEEM_ENABLED:
            parsed = _redeem_cookie_read(request.cookies.get(_REDEEM_COOKIE))
            if parsed:
                rec = redeem_db.get(parsed[0])
                in_redeem = bool(rec and rec["status"] in ("unused", "redeeming"))
    except Exception:  # noqa: BLE001 -- watermarking must never depend on a redeem lookup
        in_redeem = False
    try:
        if in_redeem:
            preview_path.write_bytes(png_bytes)          # paid via code -> clean preview
        else:
            from .pipeline.watermark import add_watermark
            # Brand-aware mark: partner skins never stamp "typortrait.com" (would divert
            # the partner's referral). `brand` is the active skin from the request.
            preview_path.write_bytes(add_watermark(png_bytes, brand=brand))
    except Exception as e:  # noqa: BLE001
        warns.warn("render", "preview_failed", f"Watermark failed: {e}")
        preview_path.write_bytes(png_bytes)

    # Persist the inputs so the paid, high-res PNG can be recomposed once at
    # download (after payment). Skip for throwaway swatch-thumbnail renders.
    if not is_thumb:
        (PRIVATE_DIR / f"{job_id}.src").write_bytes(img_bytes)
        if manual_mask_arr is not None:
            # Persist the manual background mask so the paid high-res recompose
            # reproduces the same cutout the buyer saw in the preview.
            try:
                import cv2
                ok_enc, _buf = cv2.imencode(".png", manual_mask_arr)
                if ok_enc:
                    (PRIVATE_DIR / f"{job_id}.bgmask.png").write_bytes(_buf.tobytes())
            except Exception:  # noqa: BLE001
                pass
        # Only persist the layout mask for FULL-density renders. A light preview
        # (low render_w -- used for a fast on-screen preview) deliberately does NOT
        # store its mask, so the paid /download recomposes from the recipe at full
        # render_w=2600 (the no-mask path) -- preview is fast, paid file stays crisp.
        if mask_svg and render_w_eff >= 2000:
            (PRIVATE_DIR / f"{job_id}.mask.svg").write_text(mask_svg, encoding="utf-8")
        # Record the biometric-processing consent (BIPA written release / GDPR
        # explicit consent), versioned to the exact notice wording the user saw.
        import time as _t
        (PRIVATE_DIR / f"{job_id}.biometric_consent.json").write_text(json.dumps({
            "biometric_consent": True,
            # Folded into the same required checkbox (see consent_version wording):
            # user attests they are 13+ and, for a child's photo, the parent/guardian.
            "age_guardian_attested": True,
            "consent_version": BIOMETRIC_CONSENT_VERSION,
            "ts": int(_t.time()),
            "region": _region_token(request) or None,
        }), encoding="utf-8")

    # How UNCERTAIN is the cutout? The touch-up editor exists for a matte that clipped an ear
    # or left a shoulder of background attached, and it is currently offered on every render --
    # planting doubt before the customer has looked. To offer it only when it is useful, the
    # uncertainty has to be measured.
    #
    # silhouette.confidence does not measure this: it scores framing (how big the subject is,
    # whether it touches the border), not edge quality.
    #
    # `fringe` is the width of the ambiguous band, in pixels, around the silhouette: how many
    # part-transparent pixels there are per pixel of boundary. A clean matte feathers over two
    # or three; a matte unsure where the subject ends spreads much wider. `touch` counts frame
    # edges the subject runs off, which is the other failure the editor fixes -- a clipped ear.
    #
    # REPORTED ONLY. Nothing is gated on it until there are values from real photographs, good
    # and bad, to choose a threshold from. Guessing one is how a prompt ends up hidden on the
    # renders that needed it.
    _fringe = None
    try:
        import cv2 as _cv2f
        import numpy as _npf
        _sil = getattr(an, "silhouette", None) if an is not None else None
        if _sil is not None and getattr(_sil, "soft", None) is not None:
            _sm = _npf.asarray(_sil.soft, _npf.float32) / 255.0
            _bin = (_npf.asarray(_sil.mask, _npf.uint8) > 127).astype(_npf.uint8)
            _bnd = _cv2f.morphologyEx(_bin, _cv2f.MORPH_GRADIENT, _npf.ones((3, 3), _npf.uint8))
            _nb = int(_bnd.sum())
            if _nb > 0:
                _amb = int(((_sm > 0.10) & (_sm < 0.90)).sum())
                _fringe = round(_amb / float(_nb), 2)
    except Exception:  # noqa: BLE001 -- a diagnostic must never fail a render
        _fringe = None

    (PRIVATE_DIR / f"{job_id}.json").write_text(json.dumps({
            "style": style_choice, "ink": ink_choice, "remove_bg": bool(remove_bg),
            "light": bool(light), "text": text, "uppercase": bool(uppercase),
            "min_font_px": float(cfg.min_font_px), "ground": ground_choice,
            "backdrop": backdrop_choice,   # "match your space" background -> paid recompose must match
            "ink_hex": ink_hex if ink_choice == "custom" else None,   # rebuild the custom color at download
            "flow": bool(disp_flow_eff),   # displacement message-flow -> paid recompose must match
            "disp_route": bool(disp_route),   # Mosaic/Passage rendered via the Lifelike engine -> download must too
            "aspect": aspect_choice,   # output shape (w/h) -> digital download recomposes to match
            "sunglasses": bool(sunglasses_on),   # manual opaque-lens flag -> paid recompose must match
            "sunglass_faces": sunglass_faces_sel,   # per-subject lens selection -> paid recompose must match
            "pet": bool(pet_on),   # Paws in Words -> paid recompose renders via the pet engine
            "woven": bool(woven_on),   # Woven (staging experiment) -> paid recompose renders via the pet engine as a person
            "pet_ground": pet_ground_sel if pet_on else None,
            "pet_type": (pet_type or "small") if pet_on else None,   # raw slider value, kept for reference
            "pet_type_scale": pet_type_scale if pet_on else None,   # authoritative: what actually rendered
            # Stored so a real distribution accumulates from actual customer uploads.
            # The touch-up editor should appear only when the cutout is uncertain, and
            # the threshold for that cannot be chosen from test images: measured across
            # the fixed set AND every upload on the box, the values sat in one band
            # (2.3-5.5) with no tail, because they are the same few photographs. Recorded
            # per job so the question can be answered later from real ones.
            "matte_fringe": _fringe,
            "word_scale": _disp_ws,   # displacement word size -> the paid file must
                                      # match the size the buyer approved on screen
            "ref": ref_clean, "brand": brand_clean,
        }), encoding="utf-8")

    # Likeness score (how well this render preserves the face) -- the studio
    # compares scores across styles to recommend the best one for this photo.
    try:
        from .pipeline.score import likeness_score
        likeness = likeness_score(an, png_bytes)
    except Exception:  # noqa: BLE001
        likeness = None

    # When the upload was cropped, hand the studio a small JPEG of the CROPPED
    # source so the before/after slider's "before" matches the rendered "after"
    # (the client can't reliably crop the photo itself). Main render only.
    source_url = None
    if not is_thumb and crop:
        try:
            import cv2 as _cv2
            import numpy as _np
            sa = _cv2.imdecode(_np.frombuffer(img_bytes, _np.uint8), _cv2.IMREAD_COLOR)
            if sa is not None:
                sh, sw = sa.shape[:2]
                sc = 760.0 / max(1, sw)
                if sc < 1.0:
                    sa = _cv2.resize(sa, (int(sw * sc), int(sh * sc)), interpolation=_cv2.INTER_AREA)
                sp = OUTPUTS_DIR / f"{job_id}_src.jpg"
                if _cv2.imwrite(str(sp), sa, [int(_cv2.IMWRITE_JPEG_QUALITY), 86]):
                    source_url = f"/outputs/{sp.name}"
        except Exception:  # noqa: BLE001
            source_url = None

    return JSONResponse(
        {
            "ok": True,
            "job_id": job_id,
            "job": job_id,
            "matte_fringe": _fringe,      # ambiguous px per boundary px; None if no soft matte
            "matte_conf": (round(float(getattr(an.silhouette, "confidence", 0.0)), 3)
                           if an is not None and getattr(an, "silhouette", None) is not None
                           else None),
            "faces": (len(an.faces) if an is not None else 1),   # pet path has no face analyze
            "likeness": likeness,
            "ink": ink_choice,
            "style": style_choice,
            "ground": ground_choice,
            "words_used": word_list,
            "text_runs": [
                {"region": r.region, "font_size": r.font_size, "kind": r.kind, "chars": len(r.text)}
                for r in runs
            ],
            "preview": f"/outputs/{preview_path.name}" if preview_path.exists() else None,
            "source": source_url,
            "price_cents": DOWNLOAD_PRICE_CENTS,
            "currency": CURRENCY,
            "warnings": warns.as_list(),
        }
    )


@app.get("/pricing")
def pricing() -> JSONResponse:
    """So the page can show the price up front (single source of truth = env)."""
    return JSONResponse({
        "price_cents": DOWNLOAD_PRICE_CENTS,
        "currency": CURRENCY,
        "configured": bool(STRIPE_SECRET_KEY),
    })


@app.api_route("/gallery", methods=["GET", "HEAD"], response_class=HTMLResponse)
def gallery_page(request: Request) -> HTMLResponse:
    """The storefront gallery of pre-made typortraits. Static shell; the catalog + art
    live under /static/gallery/. We inject brand-correct title / OG / H1 / lead for the
    request host, because crawlers and social scrapers don't run the client brand JS —
    so they'd otherwise see the Typortrait defaults on faithinwords.com."""
    if not GALLERY_ENABLED:
        raise HTTPException(status_code=404, detail="not found")
    page = STATIC_DIR / "gallery.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="gallery not found")
    html = page.read_text(encoding="utf-8")
    host = (request.headers.get("host", "") or "").split(":")[0].replace("www.", "").lower()
    if "faithinwords" in host:
        doctitle = "FaithInWords — Christian Portraits Created From Words of Faith"
        headline = "Christian Portraits Created Entirely From Words of Faith"
        lead = ("Discover Jesus Christ, the Blessed Virgin Mary, angels, apostles and beloved "
                "saints — each portrait intricately composed from meaningful words of Scripture, "
                "devotion and tradition.")
        desc = ("Sacred Christian portraits created entirely from words of Scripture and faith — "
                "digital downloads and fine-art prints of Jesus, Mary, angels and saints.")
        img = "https://faithinwords.com/static/gallery/art/jesus-good-shepherd.png"
        og = (f'<meta name="description" content="{desc}">'
              f'<meta property="og:type" content="website">'
              f'<meta property="og:site_name" content="FaithInWords">'
              f'<meta property="og:title" content="{headline}">'
              f'<meta property="og:description" content="{desc}">'
              f'<meta property="og:url" content="https://faithinwords.com/gallery">'
              f'<meta property="og:image" content="{img}">'
              f'<meta name="twitter:card" content="summary_large_image">'
              f'<meta name="twitter:title" content="{headline}">'
              f'<meta name="twitter:description" content="{desc}">'
              f'<meta name="twitter:image" content="{img}">')
        html = html.replace("<title>The Typortrait Gallery</title>", f"<title>{doctitle}</title>{og}", 1)
        html = html.replace("/static/favicons/typortrait/", "/static/favicons/faithinwords/")   # faith favicon on the gallery (its <head> hardcodes the typortrait set)
        html = html.replace('style="display:none;font:700 13px', 'style="display:block;font:700 13px', 1)
        html = html.replace('<h1 id="brandTitle">The Typortrait Gallery</h1>',
                            f'<h1 id="brandTitle">{headline}</h1>', 1)
        html = html.replace("Sacred figures and beloved moments, each portrait woven entirely from the words that belong to it.",
                            lead, 1)
        # Faith self-serve is now offered (a faith-skinned studio), so keep this entry
        # point instead of hiding it -- pointed at the studio, which host-brands to
        # "Faith in Words" on faithinwords.com.
        html = html.replace('<a href="/static/index.html">Make your own from a photo →</a>',
                            '<a href="/static/index.html">Create your own from a photo →</a>', 1)
        # Marketing hero/story band above the grid: explains the "made of words" concept,
        # the value, and how it works — so the storefront home isn't a bare product grid
        # (helps conversion + gives AI/search real content). Server-rendered => crawlable.
        _band = (
            '<style>'
            '.fiwhero{max-width:1000px;margin:8px auto 8px}'
            '.fiwhero .fh-top{display:grid;grid-template-columns:1.12fr .88fr;gap:34px;align-items:center}'
            '@media(max-width:760px){.fiwhero .fh-top{grid-template-columns:1fr;gap:18px}}'
            '.fiwhero .fh-eyebrow{font:700 12px/1 system-ui,-apple-system,"Segoe UI",sans-serif;letter-spacing:.2em;text-transform:uppercase;color:#b0863a;margin:0 0 8px}'
            '.fiwhero .fh-h{font-family:"Palatino Linotype",Palatino,Georgia,serif;font-weight:600;font-size:clamp(23px,3.1vw,31px);color:#2f2b57;margin:0 0 10px;line-height:1.16;text-align:left}'
            '.fiwhero .fh-p{font-size:16px;line-height:1.62;color:#4a4638;margin:0 0 13px;text-align:left}'
            '.fiwhero .fh-trust{font-size:13.5px;color:#7a7264;text-align:left}.fiwhero .fh-trust b{color:#2f2b57}'
            '.fiwhero .fh-art img{width:100%;border-radius:12px;display:block;box-shadow:0 24px 44px -26px rgba(30,22,14,.5)}'
            '.fiwhero .fh-steps{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:24px 0 4px;border-top:1px solid #e6ded0;padding-top:18px}'
            '@media(max-width:760px){.fiwhero .fh-steps{grid-template-columns:1fr;gap:12px}}'
            '.fiwhero .fh-step b{display:block;font-family:"Palatino Linotype",Palatino,Georgia,serif;color:#2f2b57;font-size:15.5px;margin-bottom:3px}'
            '.fiwhero .fh-step span{font-size:14px;color:#7a7264;line-height:1.5}'
            '</style>'
            '<section class="fiwhero">'
            '<div class="fh-top">'
            '<div class="fh-copy">'
            '<div class="fh-eyebrow">Sacred Word Art</div>'
            '<h2 class="fh-h">A face, revealed in the words that belong to it.</h2>'
            '<p class="fh-p">Every portrait in the collection is composed entirely of real, legible '
            'words &mdash; the names, titles and Scripture of its subject. Step close and the likeness dissolves '
            'into language; step back, and the face returns. Each piece is paired with a verse chosen for its subject.</p>'
            '<div class="fh-trust"><b>From $29</b> &middot; No watermark &middot; Free phone &amp; desktop wallpapers '
            '&middot; Archival prints &amp; framed</div>'
            # Self-serve entry point: browse the collection below, OR make your own sacred
            # portrait from your photo + a chosen verse (the faith-skinned studio).
            '<div style="margin-top:18px;display:flex;flex-wrap:wrap;gap:12px 16px;align-items:center">'
            '<a href="/static/index.html" style="display:inline-block;background:#2f2b57;color:#fff;'
            'text-decoration:none;font-weight:600;font-size:15px;padding:12px 22px;border-radius:10px">'
            'Create your own from a photo &rarr;</a>'
            '<span style="font-size:13.5px;color:#7a7264">Your photo, sculpted from a verse you choose.</span>'
            '</div>'
            '</div>'
            '<figure class="fh-art"><img src="/static/gallery/art/jesus-good-shepherd-loupe.jpg" '
            'alt="A sacred word portrait magnified to reveal it is made of words" loading="lazy"></figure>'
            '</div>'
            '<div class="fh-steps">'
            '<div class="fh-step"><b>1&nbsp;&middot;&nbsp;Choose a portrait</b><span>Jesus, the Blessed Mother, '
            'angels, apostles and saints &mdash; browse the collection below.</span></div>'
            '<div class="fh-step"><b>2&nbsp;&middot;&nbsp;Buy the download</b><span>A high-resolution file with no '
            'watermark, plus free phone &amp; desktop wallpapers.</span></div>'
            '<div class="fh-step"><b>3&nbsp;&middot;&nbsp;Print it anywhere</b><span>Print at home, or order '
            'archival fine-art prints and framed keepsakes.</span></div>'
            '</div>'
            '</section>')
        html = html.replace('<div class="tabs" id="tabs">', _band + '<div class="tabs" id="tabs">', 1)
    # Crawlable internal links to the collection landing pages (the grid itself is JS,
    # so bots can't follow the tabs). Brand-filtered, injected just above the trust nav.
    try:
        allow = _brand_collections(host, request.query_params.get("brand", ""))
        cat = json.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
        links = "".join(
            f'<a href="/collections/{c.get("id")}">{c.get("title")}</a>'
            for c in cat.get("collections", [])
            if c.get("id") and (allow is None or c.get("id") in allow))
        # Editorial pages (gift guides + the process story) — internal links so they
        # aren't orphaned. Faith-brand only; the guides are devotional/Catholic content.
        guide_links = ""
        if "faithinwords" in host:
            guide_links = "".join(
                f'<a href="/guides/{s}">{gg["h1"]}</a>' for s, gg in gallery_content.GUIDES.items()
            ) + '<a href="/how-its-made">How it&rsquo;s made</a>'
        if links or guide_links:
            nav = ('<nav class="colnav" style="text-align:center;margin:6px 0 0;font-size:13.5px">'
                   + ('<span style="color:#8a8172">Collections:</span> ' + links if links else '')
                   + ('<div style="margin-top:5px"><span style="color:#8a8172">Guides:</span> ' + guide_links + '</div>' if guide_links else '')
                   + '</nav>'
                   '<style>.colnav a{margin:0 7px;color:#3a3550;text-decoration:none}.colnav a:hover{text-decoration:underline}</style>')
            html = html.replace('<nav class="trustnav"', nav + '<nav class="trustnav"', 1)
    except Exception:  # noqa: BLE001
        pass
    # Structured data: Organization + WebSite entity on the storefront home (the JS grid
    # itself carries none). Brand-aware, so crawlers/AI resolve the site as an entity.
    try:
        _b = _trust_brand(host)
        _ld = json.dumps({"@context": "https://schema.org",
                          "@graph": _org_website_schema(_req_base(request), _b)})
        html = html.replace("</head>", f'<script type="application/ld+json">{_ld}</script></head>', 1)
    except Exception:  # noqa: BLE001
        pass
    return HTMLResponse(html)


def _brand_collections(host: str, brand_q: str = "") -> Optional[set]:
    """The collection ids a brand host (or ?brand= override, for staging -- staging has
    one hostname, so this is the only way to preview a non-default brand's view there)
    may show. Per-brand policy:

      FaithInWords -- every SACRED/devotional collection, computed as "all collections
        except the two secular ones" rather than a hardcoded list, so a newly added
        devotional collection (another saint, another Old Masters piece) is included
        automatically -- same "read catalog.json fresh, no restart needed" pattern
        gallery_catalog._load_items() already uses. Never historyinwords or santa-claus;
        a devotional brand must not surface secular content just because a shared
        catalog.json and a shared private-art directory happen to hold both.

      PawsInWords, LovedInWords -- no collections yet. Neither Santa Claus nor History
        in Words belongs on these brands. PawsInWords is slated for its own dedicated
        pet-portrait gallery collection in the future; until that collection actually
        exists in the catalog, this returns empty rather than guessing at an id.

      Typortrait, and anything unrecognized -- the secular flagship set: History in
        Words plus the secular-framed Santa Claus collection (see "santa-claus" in
        static/gallery/catalog.json, a tp-prefixed duplicate of the Christmas
        Collection's Santa items, kept separate so it can be sold without also
        exposing christmas's devotionally-framed items)."""
    h = (host or "").split(":")[0].lower()
    bq = (brand_q or "").lower()
    brand = bq or h
    if "faithinwords" in brand:
        try:
            cat = json.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
            return {c.get("id") for c in cat.get("collections", [])
                    if c.get("id") not in ("historyinwords", "santa-claus")}
        except Exception:  # noqa: BLE001 -- fail closed: show nothing rather than something wrong
            return set()
    if "pawsinwords" in brand or "lovedinwords" in brand:
        return set()
    return {"historyinwords", "santa-claus"}


def _sitemap_paths(host: str, brand_q: str = "") -> list:
    """URL paths for the sitemap: gallery index + each collection landing page + every
    crawlable per-item page. A brand with its own domain (faithinwords) is limited to
    its allowed collections so the sitemap can never surface a piece that brand hides.
    `brand_q` is the same ?brand= override /examples/<slug> supports -- staging has one
    hostname, so it's the only way to check a non-default brand's sitemap there."""
    paths = ["/"]
    paths += [f"/{s}" for s in _TRUST_SLUGS]     # About / FAQ / Refunds / Terms / Privacy
    # /examples/<slug> showcase pages -- only the slugs that belong to THIS brand host,
    # and only once at least one image pair for them is actually on disk (an empty
    # showcase page isn't worth a crawler's time).
    fav = _site_brand(brand_id=brand_q, host=host)["fav"]
    for slug, cat in examples_content.EXAMPLES.items():
        if cat["brand"] != fav:
            continue
        ex_dir = STATIC_DIR / "examples" / slug
        if any(_examples_pair_ready(ex_dir, img["id"]) for img in cat["images"]):
            paths.append(f"/examples/{slug}")
    if not GALLERY_ENABLED:
        return paths
    paths.append("/gallery")
    paths.append("/how-its-made")                        # the process/story page
    paths += [f"/guides/{s}" for s in gallery_content.GUIDES]   # intent/gift landing pages
    allow = _brand_collections(host, brand_q)
    try:
        cat = json.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
        for col in cat.get("collections", []):
            cid = col.get("id")
            if allow is not None and cid not in allow:
                continue
            if cid:
                paths.append(f"/collections/{cid}")
            for sec in col.get("sections", []):
                for it in sec.get("items", []):
                    iid = it.get("id")
                    if iid:
                        paths.append(f"/gallery/{iid}")
    except Exception:  # noqa: BLE001
        pass
    return list(dict.fromkeys(paths))   # dedupe, keep order


@app.api_route("/sitemap.xml", methods=["GET", "HEAD"])
def sitemap_xml(request: Request) -> Response:
    """Crawlable sitemap so Google/Pinterest discover every per-item page (the grid
    itself is JS-rendered, so bots can't find the links otherwise)."""
    base = _req_base(request)
    host = (request.headers.get("host", "") or "").split(":")[0].replace("www.", "").lower()
    brand_q = (request.query_params.get("brand", "") or "").lower()
    body = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + "".join(f"  <url><loc>{base}{p}</loc></url>\n" for p in _sitemap_paths(host, brand_q))
            + "</urlset>\n")
    return Response(content=body, media_type="application/xml")


@app.api_route("/robots.txt", methods=["GET", "HEAD"])
def robots_txt(request: Request) -> Response:
    base = _req_base(request)
    body = (f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n"
            f"# AI/LLM summary: {base}/llms.txt\n")
    return Response(content=body, media_type="text/plain")


@app.api_route("/llms.txt", methods=["GET", "HEAD"])
def llms_txt(request: Request) -> Response:
    """A concise, plain-language brand + offering summary for AI answer engines
    (the emerging llms.txt convention). Brand-aware; states what we are, what we
    sell (with prices), how it works, and the key pages — so an LLM can quote us
    accurately instead of guessing."""
    b = _trust_brand(request.headers.get("host", ""))
    base = _req_base(request)
    name, kind, support = b["name"], b["kind"], b["support"]

    if kind == "memorial":
        dig = products.price_for(products.get("digital"), True)[0]
        fr = products.price_for(products.get("framed_16x20"), True)[0]
        offers = [f"- Digital memorial portrait — ${dig/100:.0f} (high-resolution download, no watermark, plus free phone & desktop wallpapers)",
                  f"- 16x20 framed print — ${fr/100:.0f}",
                  "- \"Keep them close\" family set (framed print + smaller prints) — $149",
                  "- Gift codes, redeemable for a personalized portrait"]
        how = ["1. Upload a favorite photograph of the person being remembered.",
               "2. Choose the words — their name, the roles they filled, the qualities you loved (or paste an obituary and we draw the words from it).",
               "3. Receive a keepsake: a high-resolution digital download with free wallpapers, plus optional archival prints and framed pieces."]
        pages = [("Home", "/"), ("About", "/about"), ("FAQ", "/faq"),
                 ("Returns & Refunds", "/refunds"), ("Privacy", "/privacy"), ("Partner program", "/partners")]
    elif kind == "faith":
        dig = products.gallery_price_for(products.get("digital"))[0]
        fr = products.gallery_price_for(products.get("framed_16x20"))[0]
        offers = [f"- Digital sacred word portrait — ${dig/100:.0f} (high-resolution download, no watermark, plus free phone & desktop wallpapers)",
                  f"- Fine-art prints, gallery canvas and framed pieces — from ${fr/100:.0f}",
                  "- Curated collection sets (multiple portraits at a discount) — from $69"]
        how = ["1. Browse the collections — Jesus Christ, the Blessed Virgin Mary, angels, apostles, saints, prophets and women of faith.",
               "2. Each portrait is composed entirely of the words that belong to its subject, paired with a verse of Scripture.",
               "3. Buy the digital download (with free wallpapers) or order archival prints and framed pieces."]
        pages = [("Home / Gallery", "/gallery"), ("Portraits of Christ", "/collections/portraits-of-christ"),
                 ("About", "/about"), ("FAQ", "/faq"), ("Returns & Refunds", "/refunds"),
                 ("Privacy", "/privacy"), ("Partner program", "/partners")]
    else:
        dig = products.price_for(products.get("digital"), False)[0]
        offers = [f"- Digital word portrait — ${dig/100:.2f} (high-resolution download, no watermark)",
                  "- Fine-art prints, gallery canvas and framed pieces"]
        how = ["1. Upload a photo and choose the words that matter.",
               "2. We compose those words into a faithful likeness and render it at high resolution.",
               "3. Download it or order archival prints and framed pieces."]
        pages = [("Home / Studio", "/"), ("Gallery", "/gallery"), ("About", "/about"),
                 ("FAQ", "/faq"), ("Returns & Refunds", "/refunds"), ("Privacy", "/privacy"),
                 ("Partner program", "/partners")]

    lines = [f"# {name}", "",
             f"> {_brand_blurb(b)}", "",
             f"{name} creates portraits composed entirely of words, made from a photograph. "
             f"{name} is a brand operated by Typortrait.", "",
             "## What we offer", *offers, "",
             "## How it works", *how, "",
             "## Key pages", *[f"- {t}: {base}{p}" for t, p in pages], "",
             "## Contact", f"- Support: {support}", ""]
    return Response(content="\n".join(lines), media_type="text/plain; charset=utf-8")


# ---------------------------------------------------------------------------
# Trust pages (About / FAQ / Terms / Privacy / Refunds)
# Server-rendered and brand-aware: the same routes serve Faith in Words, Loved in
# Words and Typortrait, taking their name/home/favicon and tone from the request
# host. Standard commerce trust surface — cross-linked in every footer, listed in
# the sitemap — so shoppers (and Google) find the policies a real store must show.
# ---------------------------------------------------------------------------
_TRUST_SLUGS = ("about", "faq", "partners", "refunds", "terms", "privacy")
_TRUST_LABELS = {"about": "About", "faq": "FAQ", "partners": "Partners",
                 "refunds": "Returns &amp; Refunds", "terms": "Terms", "privacy": "Privacy"}


def _trust_brand(host: str = "", brand_id: str = "") -> dict:
    """Name / home / favicon / support-email / tone for the trust pages, resolved
    from a brand id (e.g. a staging ?brand= override) first, else the request host
    (falls back to Typortrait). brand_id is optional and defaults to host-only
    resolution, so existing callers are unaffected."""
    sb = _site_brand(brand_id=brand_id, host=host)
    domain = sb["home"].split("//", 1)[-1].strip("/")
    kind = "faith" if "faithinwords" in domain else "memorial" if "lovedinwords" in domain else "generic"
    return {"name": sb["name"], "home": sb["home"], "fav": sb["fav"],
            "domain": domain, "support": f"support@{domain}", "kind": kind}


def _trust_nav(active: str = "") -> str:
    """The shared cross-link row of trust pages (relative, so host stays intact)."""
    out = []
    for s in _TRUST_SLUGS:
        lbl = _TRUST_LABELS[s]
        out.append(f'<span>{lbl}</span>' if s == active else f'<a href="/{s}">{lbl}</a>')
    return " &middot; ".join(out)


_TRUST_TPL = '''<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>[[PT]] &middot; [[BRAND]]</title>
<meta name="description" content="[[META]]">
<link rel="canonical" href="[[URL]]">
[[FAV]]
<meta property="og:type" content="website">
<meta property="og:site_name" content="[[BRAND]]">
<meta property="og:title" content="[[PT]] &middot; [[BRAND]]">
<meta property="og:description" content="[[META]]">
<meta property="og:url" content="[[URL]]">
<meta property="og:image" content="[[OGIMAGE]]">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="[[PT]] &middot; [[BRAND]]">
<meta name="twitter:description" content="[[META]]">
<meta name="twitter:image" content="[[OGIMAGE]]">
<script type="application/ld+json">[[SCHEMA]]</script>
<style>
 /* Same design tokens as /gallery, /collections/*, /guides/* and /gallery/{item} --
    kept in sync by hand, see the note on _COLLECTION_PAGE. If you change one, change
    all five. */
 :root{--paper:#faf8f3;--card:#fff;--ink:#2d261f;--muted:#7c7468;--navy:#2f3b52;
       --line:#e8e2d6;--gold:#b07a2f;
       --serif:"Iowan Old Style","Palatino Linotype",Georgia,serif;
       --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
 *{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
  font:16px/1.7 var(--sans)}
 a{color:var(--navy)}.wrap{max-width:1060px;margin:0 auto;padding:0 22px}
 header{display:flex;align-items:center;justify-content:space-between;padding:18px 0;border-bottom:1px solid var(--line)}
 header .bm{font-family:var(--serif);font-size:20px;font-weight:600;color:var(--navy);text-decoration:none}
 header a.back{font-size:14px;color:var(--muted);text-decoration:none}
 .doc{max-width:760px;margin:0 auto;padding:34px 0 8px}
 .eyebrow{font-size:12px;letter-spacing:.22em;text-transform:uppercase;color:var(--gold);font-weight:600}
 .doc h1{font-family:var(--serif);font-weight:600;font-size:clamp(28px,4vw,40px);margin:8px 0 4px;text-wrap:balance;color:var(--ink)}
 .doc h2{font-family:var(--serif);font-weight:600;font-size:21px;color:var(--navy);margin:30px 0 6px}
 .doc p,.doc li{color:#3a342a;font-size:16px;line-height:1.72}
 .doc ul{padding-left:20px;margin:8px 0}.doc li{margin:5px 0}
 .doc .upd{color:var(--muted);font-size:13px;margin:2px 0 10px}
 .doc .lead{font-family:var(--serif);font-size:19px;line-height:1.6;color:var(--ink)}
 .doc a{color:var(--navy)}
 footer{border-top:1px solid var(--line);margin-top:40px;padding:24px 0 60px;color:var(--muted);font-size:13.5px;text-align:center}
 footer nav{margin-bottom:8px}footer nav a,footer nav span{margin:0 2px;color:var(--muted);text-decoration:none}
 footer nav a:hover{color:var(--navy)}
</style></head><body>
<div class="wrap">
 <header><a class="bm" href="[[HOME]]">[[BRAND]]</a>[[BACK]]</header>
 <article class="doc">
  <div class="eyebrow">[[EYEBROW]]</div>
  <h1>[[H1]]</h1>
  [[BODY]]
 </article>
 <footer><nav>[[NAV]]</nav>&copy; [[YEAR]] [[BRAND]].[[FOOTLINK]]</footer>
</div></body></html>'''


def _trust_doc(slug: str, b: dict) -> Optional[dict]:
    """Return {pt,eyebrow,h1,meta,body} for a brand-voiced marketing trust page
    (about / faq). The legal pages (terms/privacy/refunds) are served by the detailed
    policy routes elsewhere, not here."""
    name, support, home, kind = b["name"], b["support"], b["home"], b["kind"]

    if slug == "about":
        eyebrow = "Our Story"
        if kind == "faith":
            h1 = "About Faith in Words"
            body = f'''
 <p class="lead">{name} creates sacred Christian portraits woven entirely from words &mdash; the names, titles,
  Scripture and devotion that belong to Jesus Christ, the Blessed Virgin Mary, the angels, apostles and saints.</p>
 <p>Step close and the likeness dissolves into language; step back and the face returns. Every letter is
  meaningful: a portrait of the Good Shepherd is built from the very words that describe Him.</p>
 <h2>How each portrait is made</h2>
 <p>We begin with a classical depiction of the figure, then rebuild it line by line out of carefully chosen
  words &mdash; titles, attributes and phrases drawn from Scripture and tradition. Each finished piece is paired
  with a verse chosen for its subject, so the art and the Word belong together.</p>
 <h2>Made to keep</h2>
 <p>Every portrait is available as a high-resolution digital download &mdash; with matching phone and desktop
  wallpapers included free &mdash; and as archival fine-art prints and framed keepsakes shipped to your door.</p>
 <h2>Our promise</h2>
 <p>Reverence comes first. If a portrait ever falls short of what this subject deserves, write to us at
  <a href="mailto:{support}">{support}</a> and we will make it right.</p>'''
            meta = f"About {name} — sacred Christian portraits woven entirely from words of Scripture and devotion."
        elif kind == "memorial":
            h1 = "About Loved in Words"
            body = f'''
 <p class="lead">{name} turns a photograph of someone you love into a portrait made entirely of the words that
  describe them &mdash; their name, the roles they filled, the traits you treasured, the dates that framed a life.</p>
 <p>It is a keepsake you can hold, hang and pass down: a likeness that, read closely, becomes the story of a person.</p>
 <h2>How it works</h2>
 <p>Upload a favorite photo and tell us about them &mdash; in your own words, or by pasting an obituary or tribute
  we can gently draw from. We compose the portrait from those words and render it as a faithful likeness.</p>
 <h2>Crafted with care</h2>
 <p>Each tribute comes as a high-resolution digital download &mdash; with matching phone and desktop wallpapers
  included free, so they are never far &mdash; and as archival prints and framed keepsakes delivered to your door.</p>
 <h2>Our promise</h2>
 <p>We know what these portraits mean and when they are needed. If anything is not right, write to us at
  <a href="mailto:{support}">{support}</a> and we will take care of it with the care it deserves.</p>'''
            meta = f"About {name} — memorial portraits made from the words that describe someone you love."
        else:
            h1 = f"About {name}"
            body = f'''
 <p class="lead">{name} turns a photograph into a portrait made entirely of words &mdash; a likeness that, read
  closely, becomes the very words that describe its subject.</p>
 <h2>How it works</h2>
 <p>Upload a photo and choose the words that matter. We compose those words into a faithful likeness and render
  it at high resolution, ready to download or print.</p>
 <h2>What you get</h2>
 <p>A high-resolution digital download with matching phone and desktop wallpapers included free, plus archival
  prints and framed pieces shipped to your door.</p>
 <h2>Our promise</h2>
 <p>If a portrait ever falls short, write to us at <a href="mailto:{support}">{support}</a> and we will make it right.</p>'''
            meta = f"About {name} — portraits made entirely from words."
        return {"pt": "About", "eyebrow": eyebrow, "h1": h1, "meta": meta, "body": body}

    if slug == "faq":
        # One brand-voiced question, then a shared core.
        if kind == "faith":
            q_special = ("Is this appropriate as a gift or for my parish?",
                         "Yes. These portraits are made with reverence and are popular as gifts for baptisms, "
                         "confirmations, weddings and clergy, and as devotional art for homes, parishes and schools.")
        elif kind == "memorial":
            q_special = ("Can I use an obituary or tribute I already have?",
                         "Absolutely. Paste an obituary, eulogy or a few sentences about your loved one and we will "
                         "gently draw the words for the portrait from it &mdash; you can always edit them yourself.")
        else:
            q_special = ("Can I choose the words in the portrait?",
                         "Yes. You provide the words that matter &mdash; a name, roles, traits, a short tribute &mdash; "
                         "and the portrait is composed from them.")
        qs = [
            ("What exactly do I receive?",
             f"A high-resolution PNG (about 3600&times;4500&nbsp;px, no watermark) you can print up to poster size, "
             f"plus matching phone, desktop and square wallpapers included free. It carries a personal-use license."),
            ("Are the portraits really made of words?",
             "Yes &mdash; every portrait is composed entirely of real, legible words. Look closely (or zoom the "
             "detail image on any product page) and the likeness resolves into language."),
            q_special,
            ("Can I order a physical print?",
             "Yes. Most pieces are available as archival fine-art prints, gallery canvas and framed keepsakes, "
             "produced by our print partner and shipped to your door. Prices and sizes are on each product page."),
            ("How soon will I get it?",
             "The digital download and wallpapers are available immediately after checkout. Prints are made to "
             "order and typically ship within a few business days, plus carrier transit time."),
            ("Can I use it on my phone and computer?",
             "Yes &mdash; phone, desktop and square wallpapers are included free with every digital purchase, sized "
             "for modern screens."),
            ("What is your return policy?",
             f'See <a href="/refunds">Returns &amp; Refunds</a>. In short: if a print arrives damaged, defective or '
             f'wrong, we replace it or refund it.'),
            (("How is my information handled?" if kind == "faith"
              else "How is my photo and information handled?"),
             (f'Privately. Every portrait is pre-made, so we never ask for a photo. We collect only what we need to '
              f'deliver your order and take payment (via Stripe). See our <a href="/privacy">Privacy Policy</a>.'
              if kind == "faith" else
              f'Privately. Uploaded photos and generated files are kept only as long as needed to deliver your order '
              f'and are then automatically deleted. See our <a href="/privacy">Privacy Policy</a>.')),
            ("Still have a question?",
             f'We are happy to help &mdash; email <a href="mailto:{support}">{support}</a> and a real person will reply, '
             f'usually within one business day.'),
        ]
        body = "\n".join(f" <h2>{q}</h2>\n <p>{a}</p>" for q, a in qs)
        return {"pt": "FAQ", "eyebrow": "Questions &amp; Answers", "h1": "Frequently Asked Questions",
                "meta": f"Answers about {name} — what you receive, prints, delivery, wallpapers, returns and privacy.",
                "body": body, "qs": qs}

    if slug == "partners":
        partners_email = f"partners@{b['domain']}"
        gift = ("memorial keepsakes" if kind == "memorial"
                else "devotional gifts" if kind == "faith" else "word portraits")
        body = f'''
 <p class="lead">{name} portraits are made to be shared. Whether you have an audience, a storefront or a
  platform of your own, there&rsquo;s a way to grow with us.</p>
 <h2>Affiliate &amp; referral partners</h2>
 <p>Have an audience that would love these {gift} &mdash; a blog, a Pinterest or Instagram following, a
  newsletter, an online community? Share your personal referral link and earn a commission on every order it
  brings in. <b>Up to 30%</b>, tracked automatically to your link. Digital downloads, prints, framed keepsakes
  and multi-portrait collection sets all count.</p>
 <p><a href="/partners/affiliate-program.pdf"><b>Download the affiliate one-pager (PDF)</b> &rarr;</a></p>
 <h2>Wholesale &amp; gift shops</h2>
 <p>Bookstores, gift shops, fundraisers and event organisers can offer our framed portraits at wholesale,
  drop-shipped directly to the customer &mdash; no inventory to carry. Ask us for current wholesale pricing.</p>
 <h2>Marketplaces &amp; platforms</h2>
 <p>Run a platform your members would value this on? We offer white-label and prepaid gift-code fulfillment with
  per-referral revenue share &mdash; the same model that powers our marketplace partnerships, ready to plug into
  your checkout or memorial pages.</p>
 <h2>Let&rsquo;s talk</h2>
 <p>Tell us a little about your audience or business and we&rsquo;ll set you up. Email
  <a href="mailto:{partners_email}">{partners_email}</a> &mdash; a real person will reply, usually within one
  business day.</p>'''
        return {"pt": "Partners", "eyebrow": "Partner Program", "h1": f"Partner with {name}",
                "meta": f"Partner with {name} — affiliate & referral commissions, wholesale prints, and white-label / marketplace fulfillment.",
                "body": body}

    if slug == "how-its-made":
        s = gallery_content.STORY
        return {"pt": "How It's Made", "eyebrow": s["eyebrow"], "h1": s["h1"],
                "meta": s["meta"], "body": s["body"]}

    return None


def _render_trust(slug: str, request: Request) -> HTMLResponse:
    """Serve a brand-aware trust page. Explicit routes (below) avoid any greedy
    catch-all that could shadow other single-segment GET routes."""
    b = _trust_brand(request.headers.get("host", ""), request.query_params.get("brand", ""))
    doc = _trust_doc(slug, b)
    if not doc:
        raise HTTPException(status_code=404, detail="not_found")
    url = f"{_req_base(request)}/{slug}"
    # The gallery back-link / "Browse the gallery" footer are only valid for brands
    # that actually have at least one collection to show. Checking b["kind"] != "memorial"
    # alone (the original check) missed that PawsInWords is also "generic" kind with zero
    # collections right now (see _brand_collections) -- reusing that same function here
    # means this can never drift out of sync with the real policy again.
    _allowed = _brand_collections(request.headers.get("host", ""), request.query_params.get("brand", ""))
    has_gallery = GALLERY_ENABLED and (_allowed is None or len(_allowed) > 0)
    if has_gallery:
        back = '<a class="back" href="/gallery">&larr; The Gallery</a>'
        footlink = ' &nbsp;<a href="/gallery">Browse the whole gallery &rarr;</a>'
    else:
        back = f'<a class="back" href="/">&larr; Back to {b["name"]}</a>'
        footlink = ('' if b["kind"] != "memorial"
                    else ' &nbsp;<a href="/static/index.html?brand=lovedinwords">Create a tribute &rarr;</a>')
    # Structured data: Organization + WebSite (entity), a BreadcrumbList (Home > page),
    # and — on /faq — a FAQPage built from the Q&A (rich results + GEO fuel).
    base = _req_base(request)
    og_image = _brand_og_image(base, b)
    import html as _hh
    graph = _org_website_schema(base, b)
    graph.append({
        "@type": "BreadcrumbList", "itemListElement": [
            {"@type": "ListItem", "position": 1, "name": b["name"], "item": f"{base}/"},
            {"@type": "ListItem", "position": 2, "name": doc["pt"], "item": url},
        ]})
    if slug == "faq" and doc.get("qs"):
        graph.append({
            "@type": "FAQPage", "mainEntity": [
                {"@type": "Question", "name": _hh.unescape(re.sub("<[^>]+>", "", q)),
                 "acceptedAnswer": {"@type": "Answer", "text": _hh.unescape(re.sub("<[^>]+>", "", a))}}
                for q, a in doc["qs"]]})
    schema_ld = json.dumps({"@context": "https://schema.org", "@graph": graph})
    html = (_TRUST_TPL
            .replace("[[BODY]]", doc["body"])          # body first: may itself contain no placeholders
            .replace("[[SCHEMA]]", schema_ld)
            .replace("[[PT]]", doc["pt"])
            .replace("[[META]]", doc["meta"])
            .replace("[[URL]]", url)
            .replace("[[FAV]]", _fav_links(b["fav"]))
            .replace("[[HOME]]", b["home"])
            .replace("[[BACK]]", back)
            .replace("[[FOOTLINK]]", footlink)
            .replace("[[OGIMAGE]]", og_image)
            .replace("[[EYEBROW]]", doc["eyebrow"])
            .replace("[[H1]]", doc["h1"])
            .replace("[[NAV]]", _trust_nav(active=slug))
            .replace("[[YEAR]]", "2026")
            .replace("[[BRAND]]", b["name"]))
    return HTMLResponse(html)


@app.api_route("/about", methods=["GET", "HEAD"], response_class=HTMLResponse)
def about_page(request: Request) -> HTMLResponse:
    return _render_trust("about", request)


@app.api_route("/faq", methods=["GET", "HEAD"], response_class=HTMLResponse)
def faq_page(request: Request) -> HTMLResponse:
    return _render_trust("faq", request)


@app.api_route("/partners", methods=["GET", "HEAD"], response_class=HTMLResponse)
def partners_page(request: Request) -> HTMLResponse:
    return _render_trust("partners", request)


# ---- Pet render PROTOTYPE test page (landmark-free). Gated by env PET_TEST=1 so it is
# inert (404) in production unless explicitly enabled on a test instance. ----------------
_PET_TEST_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pet render test</title>
<style>body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,Arial;max-width:760px;margin:0 auto;padding:28px 18px;background:#f4f1ea;color:#26221c}
h1{font-weight:650;font-size:24px}.tag{font-size:13px;color:#8a8676;font-weight:400}
form{background:#fff;border:1px solid #e3ddd0;border-radius:12px;padding:18px 20px;display:flex;flex-direction:column;gap:14px;margin-top:16px}
label{font-size:13px;font-weight:600;display:block;margin-bottom:5px}
input[type=text],select,input[type=file]{width:100%;padding:10px;border:1px solid #d8d2c4;border-radius:8px;font-size:15px;background:#fff}
button{background:#2e3a5c;color:#fff;border:0;border-radius:24px;padding:12px 24px;font-size:15px;font-weight:600;cursor:pointer;align-self:flex-start}
.result{margin:18px 0}.result img{max-width:100%;border-radius:10px;border:1px solid #ddd;display:block}
.note{font-size:12.5px;color:#6b6559;line-height:1.5}</style></head><body>
<h1>Pet render test <span class="tag">landmark-free prototype</span></h1>
<p class="note">Upload a pet photo &mdash; front-facing, subject filling the frame, a clean-ish background works best. This is a crude GrabCut cutout with no realism passes: a quality gate, not the finished look.</p>
<div class="result"><!--RESULT--></div>
<form method="post" enctype="multipart/form-data">
<div><label>Photo</label><input type="file" name="image" accept="image/*" required></div>
<div><label>Words (comma-separated)</label><input type="text" name="words" value="BUDDY, GOOD BOY, LOYAL, RESCUE, FETCH, ZOOMIES, CUDDLES"></div>
<div><label>Ground</label><select name="ground">
<option value="dark">Gallery dark &mdash; the hero look</option>
<option value="mid">Neutral gray</option>
<option value="charcoal">Charcoal</option>
<option value="paper">Paper (ink look &mdash; dark-furred pets only)</option>
<option value="slate">Slate (dark-furred pets only)</option></select></div>
<button type="submit">Render</button></form></body></html>"""


def _pet_test_enabled() -> bool:
    import os
    return os.environ.get("PET_TEST", "").strip().lower() not in ("", "0", "false", "off", "no")


@app.get("/pet-test", response_class=HTMLResponse)
def pet_test_form(request: Request) -> HTMLResponse:
    if not _pet_test_enabled():
        return HTMLResponse(_not_found_page(request), status_code=404)
    return HTMLResponse(_PET_TEST_HTML.replace("<!--RESULT-->", ""))


@app.post("/pet-test", response_class=HTMLResponse)
async def pet_test_render(request: Request, image: UploadFile = File(...),
                          words: str = Form("BUDDY, GOOD BOY, LOYAL"),
                          ground: str = Form("dark")) -> HTMLResponse:
    if not _pet_test_enabled():
        return HTMLResponse(_not_found_page(request), status_code=404)
    import base64
    result = ""
    try:
        data = await image.read()
        if not data:
            raise ValueError("empty upload")
        from .pet_proto import render_pet_portrait_dispatch as render_pet_portrait
        png = await _bounded_to_thread(render_pet_portrait, data, words, ground)
        b64 = base64.b64encode(png).decode("ascii")
        result = f'<img src="data:image/png;base64,{b64}" alt="pet word-portrait">'
    except Exception as e:  # noqa: BLE001
        result = f'<p style="color:#b0403a;font-weight:600">Render failed: {e}</p>'
    return HTMLResponse(_PET_TEST_HTML.replace("<!--RESULT-->", result))


@app.api_route("/how-its-made", methods=["GET", "HEAD"], response_class=HTMLResponse)
def how_its_made_page(request: Request) -> HTMLResponse:
    if not GALLERY_ENABLED:
        raise HTTPException(status_code=404, detail="not_found")
    return _render_trust("how-its-made", request)


def _affiliate_pdf_bytes(b: dict) -> bytes:
    """A one-page, brand-aware affiliate/referral program sheet (PDF, reportlab)."""
    from io import BytesIO
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Image, Table, TableStyle

    name, domain = b["name"], b["domain"]
    partners_email = f"partners@{domain}"
    NAVY = colors.HexColor("#1a2340")
    GOLD = colors.HexColor("#a9812f")
    LINE = colors.HexColor("#e6ddcf")
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.72 * inch, bottomMargin=0.6 * inch,
                            leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                            title=f"{name} — Affiliate & Referral Program")
    ss = getSampleStyleSheet()
    EY = ParagraphStyle("EY", parent=ss["Normal"], fontSize=9.5, textColor=GOLD,
                        fontName="Helvetica-Bold", leading=12, spaceAfter=3)
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=22, leading=26, textColor=NAVY,
                        alignment=TA_LEFT, fontName="Helvetica-Bold", spaceAfter=2)
    H2 = ParagraphStyle("H2", parent=ss["Normal"], fontSize=12.5, leading=15, textColor=NAVY,
                        fontName="Helvetica-Bold", spaceBefore=9, spaceAfter=3)
    BODY = ParagraphStyle("BODY", parent=ss["Normal"], fontSize=10.5, leading=15,
                          textColor=colors.HexColor("#2b2b33"))
    LEAD = ParagraphStyle("LEAD", parent=ss["Normal"], fontSize=12, leading=16,
                          textColor=colors.HexColor("#3a3640"), spaceAfter=4)
    SMALL = ParagraphStyle("SMALL", parent=ss["Normal"], fontSize=8.5, leading=11,
                           textColor=colors.HexColor("#6f6a5f"))
    CAPTION = ParagraphStyle("CAPTION", parent=ss["Normal"], fontSize=8, leading=10,
                             textColor=colors.HexColor("#6f6a5f"), alignment=TA_CENTER)
    S = story = []
    story.append(Paragraph("PARTNER PROGRAM", EY))
    story.append(Paragraph(f"{name} &mdash; Affiliate &amp; Referral Program", H1))
    story.append(HRFlowable(width="100%", thickness=1, color=LINE, spaceBefore=6, spaceAfter=10))
    story.append(Paragraph(
        f"{name} turns photographs into portraits made entirely of words &mdash; heartfelt, giftable and easy to "
        "share, which makes them a natural fit for creators and communities. Share your link, and earn on every "
        "order you send our way.", LEAD))
    # A sample, not a mockup: the full portrait beside a loupe crop at the same density a
    # buyer sees on their own "view up close" zoom -- proof the words are actually legible,
    # not a texture filter, which is the thing a skimmed one-pager can't otherwise prove.
    # One subject per brand, not one generic photo for every pitch: a funeral home, a
    # church and a vet clinic are each shown someone the sample could plausibly be theirs.
    # FAITH has no image yet (needs a real public-domain source, not fabricated here) --
    # falls through to no sample rather than showing a mismatched one.
    _static_dir = STATIC_DIR / "partners"
    _SAMPLES = {
        "pet": ("sample-portrait-pet.jpg", "sample-loupe-pet.jpg", 632 / 1080),
        "memorial": ("sample-portrait-memorial.jpg", "sample-loupe-memorial.jpg", 680 / 1080),
        "faith": ("sample-portrait-faith.jpg", "sample-loupe-faith.jpg", 680 / 1080),
        "generic": ("sample-portrait-typortrait.jpg", "sample-loupe-typortrait.jpg", 648 / 1080),
    }
    _bucket = "pet" if "pawsinwords" in domain else (b.get("kind") if b.get("kind") in ("memorial", "faith") else "generic")
    # Named, not generic: a funeral director or a vet clinic skimming this should see
    # themselves in it, not "bloggers and Pinterest creators" with their category tacked
    # on as an afterthought. Deliberately leaves hospices and grief counselors OUT of the
    # memorial audience here -- this is a commission document, and that audience either
    # has no referral precedent (hospices) or is professionally barred from one (counselors,
    # ACA/NAADAC codes); pitching them commission belongs in a different, non-commission
    # resource sheet, not this one.
    _AUDIENCE = {
        "memorial": "Funeral homes and memorial-service providers looking to offer families a gentle keepsake, "
                    "memorial platforms and obituary sites, grief and memorial content creators, and parish or "
                    "memorial newsletters.",
        "faith": "Faith and devotional content creators, churches and ministry communities building their own "
                 "outreach, Christian gift shops and retailers, and parish or school newsletters.",
        "pet": "Pet influencers and content creators, veterinary clinics and groomers offering clients a keepsake, "
               "and shelters or rescues &mdash; ask us about a cause-marketing option where a share of each sale "
               "supports your cause instead of a commission to you.",
        "generic": "Lifestyle and gift-guide bloggers, Pinterest and Instagram creators, wedding and event "
                   "planners, and corporate-gifting platforms looking for a distinctive, personal gift.",
    }
    _pf, _lf, _loupe_ar = _SAMPLES[_bucket]
    _portrait_path = _static_dir / _pf
    _loupe_path = _static_dir / _lf
    if _portrait_path.exists() and _loupe_path.exists():
        _pw = 1.3 * inch
        _portrait_img = Image(str(_portrait_path), width=_pw, height=_pw * 1.25)
        _lw = 3.0 * inch
        _loupe_img = Image(str(_loupe_path), width=_lw, height=_lw * _loupe_ar)
        _cap1 = Paragraph("A finished portrait", CAPTION)
        _cap2 = Paragraph("Zoomed in &mdash; the words are real, not a filter", CAPTION)
        _sample_tbl = Table(
            [[_portrait_img, _loupe_img], [_cap1, _cap2]],
            colWidths=[_pw + 0.2 * inch, _lw + 0.2 * inch],
        )
        _sample_tbl.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
            ("TOPPADDING", (0, 1), (-1, 1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
        ]))
        story.append(Spacer(1, 6))
        story.append(_sample_tbl)
        story.append(Spacer(1, 4))
    story.append(Paragraph("How it works", H2))
    for t in [
        "<b>1. Get your link.</b> We give you a personal referral link (it carries a unique <font face='Courier'>?ref</font> tag).",
        "<b>2. Share it.</b> Post it, pin it, email it, or add it to your newsletter or link-in-bio.",
        "<b>3. Earn.</b> Every purchase that arrives through your link is credited to you at checkout, and you&rsquo;re paid a commission.",
    ]:
        story.append(Paragraph(t, BODY))
        story.append(Spacer(1, 3))
    story.append(Paragraph("What you&rsquo;ll earn", H2))
    story.append(Paragraph(
        "<b>Up to 30% commission</b> on every order you refer &mdash; digital downloads, fine-art prints, framed "
        "keepsakes and multi-portrait collection sets, tracked per-referral with no cap. At 30%, ten digital "
        "orders in a month is about <b>$87</b>; ten framed keepsakes (from $69) is about <b>$207</b>.", BODY))
    story.append(Paragraph("Other ways to partner", H2))
    story.append(Paragraph(
        f"Prefer wholesale or a white-label option? {name} can be offered at wholesale pricing &mdash; no "
        "inventory to hold, ships print-on-demand &mdash; or through prepaid gift codes for your members, "
        "clients or families. Ask us about either below.", BODY))
    story.append(Paragraph("Who it&rsquo;s for", H2))
    story.append(Paragraph(_AUDIENCE[_bucket], BODY))
    story.append(Paragraph("Get started", H2))
    story.append(Paragraph(
        f"Tell us a little about your audience and we&rsquo;ll set up your link. Email <b>{partners_email}</b> "
        "&mdash; a real person will reply, usually within one business day.", BODY))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.75, color=LINE, spaceAfter=6))
    story.append(Paragraph(
        f"{name} &nbsp;&middot;&nbsp; {domain} &nbsp;&middot;&nbsp; a brand operated by Typortrait", SMALL))
    doc.build(S)
    return buf.getvalue()


@app.get("/partners/affiliate-program.pdf")
def partners_affiliate_pdf(request: Request) -> Response:
    """Brand-aware affiliate one-pager, generated on the fly."""
    b = _trust_brand(request.headers.get("host", ""))
    try:
        pdf = _affiliate_pdf_bytes(b)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="pdf_error")
    slug = (b["domain"].split(".")[0] or "partner")
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{slug}-affiliate-program.pdf"'})


def _resource_sheet_pdf_bytes(b: dict) -> bytes:
    """A one-page, NON-commission resource sheet -- for hospices and grief-support
    settings, where the affiliate PDF's commission framing is the wrong document
    entirely: hospices have no referral precedent and real sensitivity around money
    changing hands, and grief counselors are professionally barred from accepting a
    referral fee at all (ACA/NAADAC codes). This sheet asks for nothing and offers
    no commission -- it exists so there is something honest to hand over, or attach
    to an email like the NHPCO outreach draft, instead of the wrong PDF."""
    from io import BytesIO
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Image, Table, TableStyle

    name, domain = b["name"], b["domain"]
    partners_email = f"partners@{domain}"
    NAVY = colors.HexColor("#1a2340")
    GOLD = colors.HexColor("#a9812f")
    LINE = colors.HexColor("#e6ddcf")
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.72 * inch, bottomMargin=0.6 * inch,
                            leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                            title=f"{name} — A Resource for the Families You Serve")
    ss = getSampleStyleSheet()
    EY = ParagraphStyle("EY", parent=ss["Normal"], fontSize=9.5, textColor=GOLD,
                        fontName="Helvetica-Bold", leading=12, spaceAfter=3)
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=20, leading=24, textColor=NAVY,
                        alignment=TA_LEFT, fontName="Helvetica-Bold", spaceAfter=2)
    H2 = ParagraphStyle("H2", parent=ss["Normal"], fontSize=12.5, leading=15, textColor=NAVY,
                        fontName="Helvetica-Bold", spaceBefore=11, spaceAfter=3)
    BODY = ParagraphStyle("BODY", parent=ss["Normal"], fontSize=10.5, leading=15.5,
                          textColor=colors.HexColor("#2b2b33"))
    LEAD = ParagraphStyle("LEAD", parent=ss["Normal"], fontSize=12, leading=16,
                          textColor=colors.HexColor("#3a3640"), spaceAfter=4)
    SMALL = ParagraphStyle("SMALL", parent=ss["Normal"], fontSize=8.5, leading=11,
                           textColor=colors.HexColor("#6f6a5f"))
    CAPTION = ParagraphStyle("CAPTION", parent=ss["Normal"], fontSize=8, leading=10,
                             textColor=colors.HexColor("#6f6a5f"), alignment=TA_CENTER)
    S = story = []
    story.append(Paragraph("A RESOURCE, NOT A PITCH", EY))
    story.append(Paragraph(f"{name} &mdash; For the Families You Serve", H1))
    story.append(HRFlowable(width="100%", thickness=1, color=LINE, spaceBefore=6, spaceAfter=10))
    story.append(Paragraph(
        f"{name} turns a favorite photograph into a portrait made entirely of words &mdash; a name, a few "
        "qualities, a memory &mdash; as a keepsake a family can hold onto. This sheet is simply so you know "
        "what it is, in case it&rsquo;s ever useful to mention. There&rsquo;s no referral fee, no commission, "
        "and nothing asked of you &mdash; just a resource, like any other you might keep on hand.", LEAD))

    _static_dir = STATIC_DIR / "partners"
    _portrait_path = _static_dir / "sample-portrait-memorial.jpg"
    _loupe_path = _static_dir / "sample-loupe-memorial.jpg"
    if _portrait_path.exists() and _loupe_path.exists():
        _pw = 1.3 * inch
        _portrait_img = Image(str(_portrait_path), width=_pw, height=_pw * 1.25)
        _lw = 3.0 * inch
        _loupe_img = Image(str(_loupe_path), width=_lw, height=_lw * (680 / 1080))
        _cap1 = Paragraph("A finished portrait", CAPTION)
        _cap2 = Paragraph("Zoomed in &mdash; woven from real words", CAPTION)
        _sample_tbl = Table(
            [[_portrait_img, _loupe_img], [_cap1, _cap2]],
            colWidths=[_pw + 0.2 * inch, _lw + 0.2 * inch],
        )
        _sample_tbl.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
            ("TOPPADDING", (0, 1), (-1, 1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
        ]))
        story.append(Spacer(1, 4))
        story.append(_sample_tbl)
        story.append(Spacer(1, 4))

    story.append(Paragraph("What a family experiences", H2))
    for t in [
        "<b>Nothing is asked up front.</b> A family uploads a photo and sees a free, full preview before any "
        "payment is mentioned &mdash; private, no account required.",
        "<b>No pressure, no urgency messaging.</b> They can take their time, come back later, or decide not "
        "to order at all. There is no countdown, no sales script.",
        "<b>Only pay if they choose to.</b> Digital keepsakes start at $29; printed and framed pieces start "
        "around $15&ndash;$69, shipped directly to them.",
    ]:
        story.append(Paragraph(t, BODY))
        story.append(Spacer(1, 3))

    story.append(Paragraph("No referral fee, by design", H2))
    story.append(Paragraph(
        "This isn&rsquo;t a commission program, and we&rsquo;re not asking you to make it one. We know referral "
        "fees are inappropriate in settings like this &mdash; for some, like licensed grief counselors, they're "
        "professionally prohibited outright. If this is ever useful to mention to a family, that&rsquo;s the "
        "whole ask. Nothing more.", BODY))

    story.append(Paragraph("If you&rsquo;d ever like more", H2))
    story.append(Paragraph(
        f"Some organizations ask us about prepaid gift codes for families, or a simple wholesale option for "
        f"a gift shop &mdash; entirely optional, and only if it&rsquo;s useful to you. Reach us anytime at "
        f"<b>{partners_email}</b>, no obligation either way.", BODY))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.75, color=LINE, spaceAfter=6))
    story.append(Paragraph(
        f"{name} &nbsp;&middot;&nbsp; {domain} &nbsp;&middot;&nbsp; a brand operated by Typortrait", SMALL))
    doc.build(S)
    return buf.getvalue()


@app.get("/partners/family-resource.pdf")
def partners_resource_pdf(request: Request) -> Response:
    """Brand-aware, non-commission resource sheet for hospice/grief-support settings."""
    b = _trust_brand(request.headers.get("host", ""))
    try:
        pdf = _resource_sheet_pdf_bytes(b)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="pdf_error")
    slug = (b["domain"].split(".")[0] or "partner")
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{slug}-family-resource.pdf"'})


# NOTE: /terms, /refunds and /privacy are served by the existing, legally-detailed
# policy pages further below (GDPR/CCPA/PIPEDA + biometric + sub-processors). We keep
# those and only make them brand-aware — we do NOT shadow them here.


@app.post("/gallery/checkout")
def gallery_checkout(request: Request, item: str = Form(...), sku: str = Form("digital"),
                     ref: str = Form("")) -> JSONResponse:
    """Create a Stripe Checkout session for a fixed gallery item. Decoupled from
    the personalized /checkout: a gallery item is pre-rendered art, validated
    against the catalog, with a master PNG on disk. Handles the digital download
    and single-variant prints (posters/canvas/framed); prints are fulfilled by
    Printful in the webhook via the item's master (no compose step)."""
    if not GALLERY_ENABLED:
        return JSONResponse({"ok": False, "error": "not_found"}, status_code=404)
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    it = gallery_catalog.get(item)
    if not it:
        return JSONResponse({"ok": False, "error": "unknown_item"}, status_code=404)
    # Brand gate: a shared catalog.json + a shared private-art directory can hold items
    # from multiple brands' collections (see _brand_collections) -- without this, any
    # brand's checkout would happily sell any OTHER brand's item, e.g. a devotional
    # portrait through the secular Typortrait storefront.
    allow = _brand_collections(request.headers.get("host", ""), request.query_params.get("brand", ""))
    if allow is not None and gallery_catalog.collection_of(item) not in allow:
        return JSONResponse({"ok": False, "error": "unknown_item"}, status_code=404)
    if gallery_catalog.master_path(item) is None:
        # Item is in the catalog but its artwork isn't in place yet.
        return JSONResponse({"ok": False, "error": "art_missing"}, status_code=409)
    product = products.get(sku)
    if not product or products.is_gallery_hidden(sku):
        return JSONResponse({"ok": False, "error": "unknown_product"}, status_code=400)
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    # Attribution: the storefront sends its brand (or an explicit ?ref) so per-brand and
    # per-partner revenue breaks out in the admin referral funnel. Sanitized; the metadata
    # ref is what _track_purchase_once records as the sale's `source`. Falls back to "gallery".
    src = re.sub(r"[^A-Za-z0-9_-]", "", ref or "")[:40] or "gallery"
    title = str(it.get("title") or "Typortrait")[:120]
    _bn = _site_brand(host=request.headers.get("host", "")).get("name", "Typortrait")   # brand for the Stripe line item
    _desc = _stmt_desc(_bn)                                                              # brand card statement descriptor
    # Per-item digital price: the catalog item may carry a `price` (in dollars); use
    # it when present, else the gallery digital price. The value comes from the trusted
    # catalog on disk -- never from the request -- so a buyer cannot set their own price.
    digital_cents = products.gallery_price_for(product, item_id=item)[0]
    try:
        _p = float(str(it.get("price") or "").strip())
        if _p > 0:
            digital_cents = int(round(_p * 100))
    except (TypeError, ValueError):
        pass

    # --- Digital download ----------------------------------------------------
    if not product.physical:
        try:
            session = _create_checkout(_desc,
                mode="payment",
                line_items=[{
                    "quantity": 1,
                    "price_data": {
                        "currency": CURRENCY,
                        "unit_amount": digital_cents,
                        "product_data": {"name": f"{_bn} — {title} (digital download)"},
                    },
                }],
                metadata={"gallery_item": item, "ref": src},
                success_url=f"{_req_base(request)}/gallery/download?item={item}&session_id={{CHECKOUT_SESSION_ID}}",
                cancel_url=f"{_req_base(request)}/gallery?canceled=1",
            )
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "stripe_error", "detail": str(e)}, status_code=502)
        return JSONResponse({"ok": True, "url": session.url})

    # --- Physical print ------------------------------------------------------
    if not PRINTFUL_API_TOKEN:
        return JSONResponse({"ok": False, "error": "fulfillment_unconfigured"}, status_code=503)
    # The gallery sells single-variant prints only (posters/canvas/framed). Sized
    # apparel, memorial-only bundles, etc. are out of scope for the storefront.
    if product.memorial_only or product.size_variants or product.bundle_items or not product.printful_variant_id:
        return JSONResponse({"ok": False, "error": "unsupported_product"}, status_code=409)
    variant_id = product.printful_variant_id
    eff_price, eff_ship = products.gallery_price_for(product, item_id=item)   # Sacred Collection schedule
    order_id = uuid.uuid4().hex[:16]
    line_items: List[dict] = [{
        "quantity": 1,
        "price_data": {
            "currency": CURRENCY,
            "unit_amount": eff_price,
            "product_data": {"name": f"{_bn} — {title} — {product.name}"},
        },
    }]
    if eff_ship > 0:
        line_items.append({
            "quantity": 1,
            "price_data": {"currency": CURRENCY, "unit_amount": eff_ship,
                           "product_data": {"name": "Shipping (USA)"}},
        })
    try:
        session = _create_checkout(_desc,
            mode="payment",
            line_items=line_items,
            metadata={"gallery_item": item, "sku": sku, "order_id": order_id, "ref": src},
            shipping_address_collection={"allowed_countries": ["US"]},
            phone_number_collection={"enabled": True},
            success_url=f"{_req_base(request)}/order/{order_id}?session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{_req_base(request)}/gallery?canceled=1",
        )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "stripe_error", "detail": str(e)}, status_code=502)
    try:
        # job_id carries the gallery item with a sentinel prefix so the shared
        # fulfillment/order machinery can tell gallery orders from personalized ones.
        orders_db.create_pending(
            order_id=order_id, stripe_session_id=session.id, job_id=f"gallery:{item}",
            sku=sku, size=None, variant_id=variant_id, price_cents=eff_price,
            shipping_cents=eff_ship, currency=CURRENCY, ref=src,
        )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "order_persist_failed", "detail": str(e)}, status_code=500)
    return JSONResponse({"ok": True, "url": session.url, "order_id": order_id})


def _gallery_print_file(item: str, aspect: float = _PRINT_ASPECT) -> Optional[Path]:
    """Return a print-ready master for a gallery item, padded to `aspect` (the
    product's true width/height) with the art's own background so it's never
    cropped or stretched. Cached per (item, aspect). Mirrors what _ensure_clean_png
    does for personalized jobs, but the gallery master is fixed art (no compose)."""
    src = gallery_catalog.master_path(item)
    if src is None:
        return None
    cache_dir = PRIVATE_DIR / "gallery" / "_print"
    out = cache_dir / f"{item}_{aspect:.4f}.png"
    if out.exists():
        return out
    try:
        import cv2
        from .pipeline.tonal import _fit_print_canvas
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)   # BGR
        if img is None:
            return src
        ground = [int(c) for c in img[0, 0].tolist()]   # corner pixel = the art's ground (BGR)
        fitted = _fit_print_canvas(img, ground, aspect)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), fitted)
        return out
    except Exception:  # noqa: BLE001 -- fall back to the unpadded master
        return src


@app.api_route("/gallery/printful-fetch/{item}", methods=["GET", "HEAD"])
def gallery_printful_fetch(item: str, exp: int, sig: str, a: float = _PRINT_ASPECT):
    """Signed, time-limited URL Printful fetches a gallery item's print master
    from. Same HMAC scheme as /printful-fetch; `a` selects the product aspect."""
    if not GALLERY_ENABLED:
        raise HTTPException(status_code=404, detail="not found")
    if not printful.verify_signed_url(item, exp, sig):
        raise HTTPException(status_code=403, detail="invalid_or_expired_signature")
    aspect = min(2.0, max(0.4, float(a)))
    path = _gallery_print_file(item, aspect)
    if path is None:
        raise HTTPException(status_code=404, detail="unknown_item")
    return FileResponse(str(path), media_type="image/png")


@app.get("/gallery/download")
def gallery_download(request: Request, item: str, session_id: str, fmt: str = "zip"):
    """Serve a paid gallery item after verifying its Stripe session. Default (fmt=zip)
    is the full 'digital everywhere' bundle — master + phone/desktop/square wallpapers
    + read-me; fmt=png is the single master. Falls back to the master if the bundle
    can't be built."""
    if not GALLERY_ENABLED:
        return JSONResponse({"ok": False, "error": "not_found"}, status_code=404)
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    try:
        sess = stripe.checkout.Session.retrieve(session_id)
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "bad_session"}, status_code=400)
    paid = getattr(sess, "payment_status", None) == "paid"
    meta = getattr(sess, "metadata", None)
    meta_item = getattr(meta, "gallery_item", None) if meta is not None else None
    if not paid or meta_item != item:
        return JSONResponse({"ok": False, "error": "not_paid"}, status_code=402)
    # Brand-aware filename: same endpoint serves the general gallery AND FaithInWords.com
    # (see gallery_item_page above) -- the delivered file name must follow the host the
    # buyer actually checked out on, not always name the FaithInWords pilot.
    host = (request.headers.get("host") or "").lower()
    brand_prefix = "FaithInWords" if "faithinwords" in host else "Typortrait"
    if fmt != "png":
        bundle = _ensure_gallery_bundle(item, brand_prefix)
        if bundle is not None:
            return FileResponse(str(bundle), media_type="application/zip",
                                filename=f"{brand_prefix}-{item}.zip")
    path = gallery_catalog.master_path(item)
    if path is None:
        return JSONResponse({"ok": False, "error": "art_missing"}, status_code=404)
    return FileResponse(str(path), media_type="image/png", filename=f"{brand_prefix.lower()}-{item}.png")


# ---------------------------------------------------------------------------
# Curated collection sets (multi-portrait digital bundles)
# A "set" is several DIFFERENT gallery portraits sold together as one discounted
# digital purchase (distinct from products.py bundle_items, which are multiple
# PRINTS of ONE artwork). Sets are derived from the catalog sections so they stay
# in sync, gated by the same brand collection allowlist, and fulfilled as a ZIP of
# every included portrait's high-resolution PNG.
# ---------------------------------------------------------------------------
_BUNDLE_TIERS = {2: 4900, 3: 6900, 4: 8500, 5: 9900, 6: 11500, 7: 13500, 8: 14900}


def _bundle_price_cents(n: int, complete: bool = False) -> Optional[int]:
    """Set price for n portraits — always a real discount vs buying singly. Tiered for
    small sets, ~$17/portrait beyond the table. None if too small to bundle (<3)."""
    if n < 3:
        return None
    return _BUNDLE_TIERS.get(n, n * 1700)


def _item_digital_cents(it: Optional[dict]) -> int:
    """A gallery item's individual digital price in cents (per-item override, else
    the Sacred Collection digital price). Mirrors the item page."""
    base = products.gallery_price_for(products.get("digital"), item_id=(it or {}).get("id"))[0]
    try:
        p = float(str((it or {}).get("price") or "").strip())
        if p > 0:
            return int(round(p * 100))
    except (TypeError, ValueError):
        pass
    return base


def _build_bundle(col: dict, part: str) -> Optional[dict]:
    """Resolve a set from a collection + part ('all' = whole collection, else a
    section id). Only items whose art exists are counted. None if it can't form a
    sensible set (needs >=3 portraits with art)."""
    cid = str(col.get("id") or "")
    complete = (part == "all")
    if complete:
        items = [i for sec in col.get("sections", []) for i in sec.get("items", [])]
        ctitle = str(col.get("title") or "Collection")
        title = f"{ctitle} — Complete Set"
        subtitle = "Every portrait in the collection"
    else:
        sec = next((s for s in col.get("sections", []) if s.get("id") == part), None)
        if not sec:
            return None
        items = sec.get("items", [])
        stitle = str(sec.get("title") or "")
        title = f"{stitle} — Complete Set"
        subtitle = f"All of {stitle}"
    ids = [i["id"] for i in items if i.get("id") and gallery_catalog.art_path(i["id"]) is not None]
    n = len(ids)
    if n < 3:
        return None
    price = _bundle_price_cents(n, complete=complete)
    if price is None:
        return None
    total = sum(_item_digital_cents(gallery_catalog.get(x)) for x in ids)
    return {"id": f"{cid}--{part}", "collection_id": cid, "part": part, "complete": complete,
            "title": title, "subtitle": subtitle, "item_ids": ids, "n": n,
            "price_cents": price, "individual_cents": total, "save_cents": max(0, total - price)}


def _gallery_bundles_for(collection_id: str) -> list:
    """Every set offered for a collection: the whole-collection set (flagship, first)
    then one set per eligible section, in catalog order."""
    try:
        cat = json.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    col = next((c for c in cat.get("collections", []) if c.get("id") == collection_id), None)
    if not col:
        return []
    out = []
    whole = _build_bundle(col, "all")
    if whole:
        out.append(whole)
    secs = col.get("sections", [])
    if len(secs) >= 2:   # single-section collection -> the whole-set already covers it
        for sec in secs:
            b = _build_bundle(col, str(sec.get("id") or ""))
            if b:
                out.append(b)
    return out


def _gallery_bundle(bundle_id: str) -> Optional[dict]:
    """Resolve a single set by id ('{collection}--{part}')."""
    if "--" not in (bundle_id or ""):
        return None
    cid, part = bundle_id.split("--", 1)
    try:
        cat = json.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    col = next((c for c in cat.get("collections", []) if c.get("id") == cid), None)
    return _build_bundle(col, part) if col else None


def _bundle_set_readme(b: dict, label: str = "Typortrait") -> str:
    lines = "\n".join(f"  • {str((gallery_catalog.get(x) or {}).get('title') or x)}.png"
                      for x in b["item_ids"])
    site = {"LovedInWords": "LovedInWords.com", "FaithInWords": "FaithInWords.com",
            "PawsInWords": "PawsInWords.com"}.get(label, "Typortrait.com")
    signoff = (f"With gratitude,\n{site}  ·  powered by Typortrait\n"
               if label in ("LovedInWords", "FaithInWords", "PawsInWords") else f"Thank you,\n{site}\n")
    return (f"{b['title']}\n{'='*len(b['title'])}\n\n"
            f"Thank you. This set includes {b['n']} high-resolution word portraits, "
            "each with no watermark — print them at home or at any photo lab, up to poster size:\n\n"
            f"{lines}\n\n"
            "Each file is a full-quality PNG. For personal use — not for resale or redistribution.\n\n"
            f"{signoff}")


def _ensure_bundle_zip(bundle_id: str, label: str = "Typortrait") -> Optional[Path]:
    """Build (once, cached) the ZIP for a set: every included portrait's high-res PNG
    + a read-me. None if the set is unknown or no art could be added. Cached per
    (bundle, label) -- see _ensure_gallery_bundle for why the brand belongs in the key."""
    b = _gallery_bundle(bundle_id)
    if b is None:
        return None
    safe = re.sub(r"[^a-z0-9]+", "-", bundle_id.lower()).strip("-")
    safe_label = re.sub(r"[^A-Za-z0-9]+", "", label) or "Typortrait"
    zip_path = PRIVATE_DIR / f"bundleset-{safe}.{safe_label}.zip"
    if zip_path.exists():
        return zip_path
    try:
        import zipfile
        tmp = zip_path.with_suffix(".zip.tmp")
        added = 0
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for iid in b["item_ids"]:
                mp = gallery_catalog.master_path(iid)
                if mp is None:
                    continue
                it = gallery_catalog.get(iid) or {}
                nm = re.sub(r"[^A-Za-z0-9 &-]", "", str(it.get("title") or iid)).strip() or iid
                z.writestr(f"{nm}.png", Path(mp).read_bytes())
                added += 1
            z.writestr("Read Me.txt", _bundle_set_readme(b, label))
        if added == 0:
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(zip_path)
        return zip_path
    except Exception:  # noqa: BLE001
        return None


@app.post("/gallery/bundle/checkout")
def gallery_bundle_checkout(request: Request, bundle: str = Form(...), ref: str = Form("")) -> JSONResponse:
    """Create a Stripe Checkout session for a curated collection set (digital)."""
    if not GALLERY_ENABLED:
        return JSONResponse({"ok": False, "error": "not_found"}, status_code=404)
    b = _gallery_bundle(bundle)
    if not b:
        return JSONResponse({"ok": False, "error": "unknown_bundle"}, status_code=404)
    allow = _brand_collections(request.headers.get("host", ""), request.query_params.get("brand", ""))
    if allow is not None and b["collection_id"] not in allow:
        return JSONResponse({"ok": False, "error": "unknown_bundle"}, status_code=404)
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    src = re.sub(r"[^A-Za-z0-9_-]", "", ref or "")[:40] or "gallery"
    _bn = _site_brand(host=request.headers.get("host", "")).get("name", "Typortrait")
    _desc = _stmt_desc(_bn)
    order_id = uuid.uuid4().hex[:16]
    line_items = [{
        "quantity": 1,
        "price_data": {"currency": CURRENCY, "unit_amount": b["price_cents"],
                       "product_data": {"name": f"{_bn} — {b['title']} ({b['n']} digital portraits)"}},
    }]
    try:
        session = _create_checkout(_desc,
            mode="payment", line_items=line_items,
            metadata={"bundle": b["id"], "sku": "digital", "order_id": order_id, "ref": src},
            success_url=f"{_req_base(request)}/order/{order_id}?session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{_req_base(request)}/collections/{b['collection_id']}?canceled=1",
        )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "stripe_error", "detail": str(e)}, status_code=502)
    try:
        orders_db.create_pending(
            order_id=order_id, stripe_session_id=session.id, job_id=f"bundle:{b['id']}",
            sku="digital", size=None, variant_id=None, price_cents=b["price_cents"],
            shipping_cents=0, currency=CURRENCY, ref=src,
        )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "order_persist_failed", "detail": str(e)}, status_code=500)
    return JSONResponse({"ok": True, "url": session.url, "order_id": order_id})


@app.get("/gallery/bundle/download")
def gallery_bundle_download(request: Request, bundle: str, session_id: str):
    """Serve a paid collection set as a ZIP after verifying its Stripe session."""
    if not GALLERY_ENABLED:
        return JSONResponse({"ok": False, "error": "not_found"}, status_code=404)
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    try:
        sess = stripe.checkout.Session.retrieve(session_id)
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "bad_session"}, status_code=400)
    paid = getattr(sess, "payment_status", None) == "paid"
    meta = getattr(sess, "metadata", None)
    meta_bundle = getattr(meta, "bundle", None) if meta is not None else None
    if not paid or meta_bundle != bundle:
        return JSONResponse({"ok": False, "error": "not_paid"}, status_code=402)
    host = (request.headers.get("host") or "").lower()
    brand_prefix = "FaithInWords" if "faithinwords" in host else "Typortrait"
    z = _ensure_bundle_zip(bundle, brand_prefix)
    if z is None:
        return JSONResponse({"ok": False, "error": "art_missing"}, status_code=404)
    safe = re.sub(r"[^A-Za-z0-9]+", "-", bundle).strip("-")
    return FileResponse(str(z), media_type="application/zip", filename=f"{brand_prefix}-{safe}.zip")


_ITEM_PAGE = '''<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
[[FAV]]
[[TRACKING]]
<title>[[TITLE]] &mdash; Sacred Word Portrait &middot; [[BRAND]]</title>
<meta name="description" content="[[DESC]]">
<link rel="canonical" href="[[URL]]">
<meta property="og:type" content="product">
<meta property="og:site_name" content="[[BRAND]]">
<meta property="og:title" content="[[TITLE]] &mdash; Sacred Word Portrait">
<meta property="og:description" content="[[DESC]]">
<meta property="og:image" content="[[IMG]]">
<meta property="og:image:width" content="900"><meta property="og:image:height" content="1125">
<meta property="og:url" content="[[URL]]">
<meta property="product:price:amount" content="[[PRICE]]">
<meta property="product:price:currency" content="[[CUR]]">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="[[TITLE]] &mdash; Sacred Word Portrait">
<meta name="twitter:description" content="[[DESC]]">
<meta name="twitter:image" content="[[IMG]]">
<script type="application/ld+json">[[LD]]</script>
<style>
 /* Same design tokens as /gallery, /collections/* and /guides/* -- kept in sync by
    hand, see the note on _COLLECTION_PAGE. If you change one, change all four. */
 :root{--paper:#faf8f3;--card:#fff;--ink:#2d261f;--muted:#7c7468;--navy:#2f3b52;
       --line:#e8e2d6;--gold:#b07a2f;
       --serif:"Iowan Old Style","Palatino Linotype",Georgia,serif;
       --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
 *{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
  font:16px/1.6 var(--sans)}
 .serif{font-family:var(--serif)}
 a{color:var(--navy)}.wrap{max-width:1060px;margin:0 auto;padding:0 22px}
 header{display:flex;align-items:center;justify-content:space-between;padding:18px 0;border-bottom:1px solid var(--line)}
 header .bm{font-family:var(--serif);font-size:20px;font-weight:600;color:var(--navy);text-decoration:none}
 header a.back{font-size:14px;color:var(--muted);text-decoration:none}
 .product{display:grid;grid-template-columns:1fr 1fr;gap:44px;padding:40px 0 24px;align-items:start}
 @media(max-width:760px){.product{grid-template-columns:1fr;gap:26px}}
 .frame{background:#0c1730;border-radius:4px;overflow:hidden;box-shadow:0 30px 60px -28px rgba(20,16,10,.5);aspect-ratio:4/5}
 .frame img{width:100%;height:100%;display:block;object-fit:contain}
 .thumbs{display:flex;gap:10px;margin-top:12px}
 .th{flex:0 0 auto;width:84px;padding:0;border:2px solid transparent;border-radius:8px;overflow:hidden;background:#0c1730;cursor:pointer}
 .th.on{border-color:var(--gold)} .th img{width:100%;height:70px;object-fit:cover;display:block}
 .receive{border-top:1px solid var(--line);margin-top:20px;padding-top:16px}
 .receive h3{font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);margin:0 0 8px}
 .receive ul{margin:0;padding-left:18px;font-size:14px;line-height:1.7;color:var(--ink)}
 .about{border-top:1px solid var(--line);margin-top:34px;padding-top:20px;max-width:70ch}
 .about h2{font-family:var(--serif);font-weight:600;font-size:22px;color:var(--navy);margin:0 0 10px}
 .about p{font-size:16.5px;line-height:1.7;color:#3a342a;margin:0 0 12px}.about p:last-child{margin-bottom:0}
 .about i{color:var(--navy);font-style:italic}
 .related{border-top:1px solid var(--line);margin-top:34px;padding-top:24px}
 .related h2{font-family:var(--serif);font-weight:600;font-size:22px;color:var(--navy);margin:0 0 16px}
 .relgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
 @media(max-width:640px){.relgrid{grid-template-columns:repeat(2,1fr)}}
 .relcard{text-decoration:none;color:var(--ink)} .relcard img{width:100%;aspect-ratio:4/5;object-fit:cover;border-radius:8px;display:block;background:#0c1730}
 .relcard span{display:block;font-family:var(--serif);font-size:14px;margin-top:7px;text-align:center}
 .eyebrow{font-size:12px;letter-spacing:.22em;text-transform:uppercase;color:var(--gold);font-weight:600}
 h1{font-family:var(--serif);font-weight:600;font-size:clamp(30px,4.4vw,44px);margin:10px 0 4px;text-wrap:balance}
 .price{font-family:var(--serif);font-size:30px;color:var(--navy);margin:14px 0 2px}
 .pnote{color:var(--muted);font-size:14px;margin:0 0 18px}
 .scripture{border-left:3px solid var(--gold);margin:16px 0 4px;padding:3px 0 3px 15px}
 .scripture .scr-eyebrow{font-size:10.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--gold);margin:0 0 5px;font-weight:600}
 .scripture p{font-family:var(--serif);font-style:italic;font-size:17px;line-height:1.5;color:var(--ink);margin:0 0 5px}
 .scripture cite{font-style:normal;font-size:11.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--gold)}
 .buy{width:100%;background:var(--navy);color:#fff;border:none;border-radius:10px;padding:15px;font-size:16px;font-weight:600;cursor:pointer}
 .buy:hover{background:#233a6b}
 .prints{margin-top:22px}.prints h3{font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);margin:0 0 10px}
 .opt{width:100%;display:flex;justify-content:space-between;align-items:center;gap:10px;background:var(--card);
  border:1px solid var(--line);border-radius:9px;padding:12px 14px;margin-bottom:9px;cursor:pointer;text-align:left;font:inherit;color:var(--ink)}
 .opt:hover{border-color:var(--navy)}.opt:disabled{opacity:.55;cursor:default}.opt small{color:var(--muted)}
 .opt b{font-size:16px;white-space:nowrap}
 .soon{color:var(--muted);font-size:13px;margin:4px 0 0}.err{color:#b0331f;font-size:14px;min-height:20px;margin-top:8px}
 .woven{border-top:1px solid var(--line);margin-top:20px;padding-top:16px}
 .woven h3{font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);margin:0 0 8px}
 .woven p{font-size:12.5px;line-height:2;letter-spacing:.06em;text-transform:uppercase;color:#8a7f6a;margin:0}
 footer{border-top:1px solid var(--line);margin-top:30px;padding:26px 0 60px;color:var(--muted);font-size:13.5px;text-align:center}
 footer nav{margin-bottom:9px}footer nav a{margin:0 6px;color:var(--muted);text-decoration:none}footer nav a:hover{color:var(--navy)}
</style></head><body>
<div class="wrap">
 <header><a class="bm" href="/gallery">[[BRAND]]</a><a class="back" href="/gallery">&larr; The Gallery</a></header>
 <div class="product">
  <div class="media">
   <div class="frame"><img id="mainart" src="[[ART]]" alt="[[TITLE]] &mdash; sacred word portrait"></div>
   <div class="thumbs" id="thumbs">
    <button class="th on" data-src="[[ART]]"><img src="[[ART]]" alt=""></button>
    <button class="th" data-src="[[CLOSEUP]]"><img src="[[CLOSEUP]]" alt="Close-up of the words"></button>
    <button class="th" data-src="[[LOUPE]]"><img src="[[LOUPE]]" alt="Detail &mdash; made of real words"></button>
    <button class="th" data-src="[[FRAMED]]"><img src="[[FRAMED]]" alt="Framed on a wall"></button>
   </div>
   <div class="woven"><h3>Woven from these words</h3><p>[[WORDS]]</p></div>
  </div>
  <div class="panel">
   <div class="eyebrow">[[CAT]]</div>
   <h1>[[TITLE]]</h1>
   <p class="serif" style="color:var(--muted);margin:2px 0 0">A portrait woven entirely from the names and titles that belong to [[SUBJECT]].</p>
   [[SCRIPTUREBLOCK]]
   <div class="price">$[[PRICE]]</div>
   <p class="pnote">High-res download + free phone &amp; desktop wallpapers &mdash; no watermark, print it anywhere.</p>
   <button class="buy" id="buyDigital">Buy the digital download</button>
   <div class="err" id="err"></div>
   <div class="prints"><h3>Order it as a print</h3>[[PRINTS]][[SOON]]</div>
   <div class="receive"><h3>What you receive</h3><ul>
    <li>High-resolution PNG, about 3600&times;4500&nbsp;px &mdash; no watermark</li>
    <li>Matching <b>phone &amp; desktop wallpapers</b> &mdash; included free</li>
    <li>Print at home or any lab, up to poster size</li>
    <li>Personal-use license &mdash; not for resale or redistribution</li>
   </ul></div>
  </div>
 </div>
 [[ABOUT]]
 [[RELATEDSECTION]]
 <footer><nav>[[TRUSTNAV]]</nav>Each portrait is rendered entirely from the words that belong to its subject. &nbsp;&middot;&nbsp; <a href="/gallery">Browse the whole gallery &rarr;</a></footer>
</div>
<script>
var ITEM=[[ITEMJSON]];
var BRANDREF=[[BRANDREF]];
// Attribution: ?ref (e.g. from a Pinterest pin) wins, else the brand default, so
// referral traffic to this page shows up per-source in the admin funnel.
var PINREF=((new URLSearchParams(location.search).get('ref')||'').replace(/[^A-Za-z0-9_-]/g,'').slice(0,40))||BRANDREF;
function err(m){document.getElementById('err').textContent=({payments_unconfigured:"Checkout isn't available here yet.",fulfillment_unconfigured:"Prints aren't available right now — the digital download is ready.",art_missing:"This piece is being finished — check back soon.",unknown_item:"This piece isn't available right now."}[m])||"Couldn't start checkout — please try again.";}
async function buy(sku,btn){var o=btn.innerHTML;btn.disabled=true;document.getElementById('err').textContent='';
 try{var fd=new FormData();fd.append('item',ITEM);fd.append('sku',sku);fd.append('ref',PINREF);
  var r=await fetch('/gallery/checkout',{method:'POST',body:fd});var d=await r.json();
  if(d.ok&&d.url){location.href=d.url;return;}err(d.error);}catch(_){err();}
 btn.disabled=false;btn.innerHTML=o;}
document.getElementById('buyDigital').onclick=function(){this.textContent='Opening secure checkout…';buy('digital',this);};
document.querySelectorAll('.opt').forEach(function(b){if(!b.disabled)b.onclick=function(){buy(b.dataset.sku,b);};});
var _main=document.getElementById('mainart');
document.querySelectorAll('#thumbs .th').forEach(function(b){b.onclick=function(){if(_main)_main.src=b.dataset.src;document.querySelectorAll('#thumbs .th').forEach(function(x){x.classList.remove('on');});b.classList.add('on');};});
</script></body></html>'''


@app.api_route("/gallery/{item_id}", methods=["GET", "HEAD"], response_class=HTMLResponse)
def gallery_item_page(item_id: str, request: Request) -> HTMLResponse:
    """Per-item landing page: its own crawlable URL with Open Graph / Rich Pin /
    Twitter meta + Product structured data, and buy buttons that open Stripe Checkout
    via /gallery/checkout. This is the destination for Pinterest/Instagram/Google
    referral traffic (a pin or shared link lands on a real product page)."""
    import html as _h
    import json as _j
    if not GALLERY_ENABLED:
        raise HTTPException(status_code=404, detail="not_found")
    it = gallery_catalog.get(item_id)
    if not it or gallery_catalog.art_path(item_id) is None:
        raise HTTPException(status_code=404, detail="not_found")
    # Brand gate -- see _brand_collections: a shared catalog + shared private-art
    # directory can hold another brand's items, and this crawlable per-item page is a
    # direct/shared-link entry point that never goes through the client-side JS filter
    # the browsable grid uses, so it needs its own server-side check.
    allow = _brand_collections(request.headers.get("host", ""), request.query_params.get("brand", ""))
    if allow is not None and gallery_catalog.collection_of(item_id) not in allow:
        raise HTTPException(status_code=404, detail="not_found")

    base = _req_base(request)
    og_base = PUBLIC_BASE_URL.rstrip("/")                 # absolute + scraper-reachable
    page_url = f"{base}/gallery/{item_id}"
    img_abs = f"{og_base}/static/gallery/art/{item_id}.png"
    title = str(it.get("title") or "Sacred Word Portrait")
    subject = str(it.get("subject") or "").strip() or title   # grammatical tagline subject
    words = " ".join(str(it.get("words") or "").split())
    cat = str(it.get("category") or "Sacred Figures")
    scrip = str(it.get("scripture") or "").strip()
    scrip_ref = str(it.get("scripture_ref") or "").strip()
    # Editorial "publisher" content (pilot): a Douay-Rheims scripture override + an
    # "About this portrait" block. Absent for items without an entry -> page unchanged.
    _pc = gallery_content.PORTRAIT_CONTENT.get(item_id) or {}
    if _pc.get("scripture"):
        scrip, scrip_ref = _pc["scripture"], _pc["scripture_ref"]
    about_block = (f'<section class="about"><h2>About this portrait</h2>{_pc["about"]}</section>'
                   if _pc.get("about") else "")
    # Brand-aware: the same item page serves the general gallery AND FaithInWords.com,
    # so the wordmark/site name/schema brand follow the host the visitor is on.
    host = (request.headers.get("host") or "").lower()
    site_brand = _site_brand(brand_id=request.query_params.get("brand", ""), host=host)
    brand = site_brand["name"]
    brand_ref = "faithinwords" if "faithinwords" in host else "gallery"   # default sale attribution

    digital_cents = products.gallery_price_for(products.get("digital"), item_id=it.get("id"))[0]   # gallery channel
    try:
        _p = float(str(it.get("price") or "").strip())
        if _p > 0:
            digital_cents = int(round(_p * 100))
    except (TypeError, ValueError):
        pass
    price = f"{digital_cents / 100:.2f}"
    if scrip:
        desc = (f"{title}: a word portrait woven from the names and titles of {subject} — "
                f"paired with the verse “{scrip}” ({scrip_ref}). Digital download + archival prints.")[:300]
    else:
        desc = (f"{title} — a typographic portrait woven entirely from the words that belong to "
                f"them. High-resolution digital download and archival prints.")[:185]
    scripture_block = (f'<blockquote class="scripture"><div class="scr-eyebrow">Paired with Scripture</div>'
                       f'<p>&ldquo;{_h.escape(scrip)}&rdquo;</p>'
                       f'<cite>{_h.escape(scrip_ref)}</cite></blockquote>') if scrip else ""

    prints = [p for p in products.public_catalog(gallery=True, item_id=it.get("id"))
              if p["physical"] and not p["memorial_only"] and not p["sizes"]
              and p["orientation"] == "portrait"]   # gallery masters are 4:5 portrait -> portrait prints only
    live = bool(PRINTFUL_API_TOKEN)
    prints_html = "".join(
        f'<button class="opt" data-sku="{_h.escape(p["sku"])}"{"" if live else " disabled"}>'
        f'<span>{_h.escape(p["name"])}<br><small>+ ${p["shipping_cents"]/100:.2f} shipping</small></span>'
        f'<b>${p["price_cents"]/100:.2f}</b></button>' for p in prints)
    soon = "" if live else '<p class="soon">Prints arrive soon — the digital download is ready now.</p>'

    ld = _j.dumps({
        "@context": "https://schema.org/", "@type": "Product",
        "name": f"{title} — Sacred Word Portrait", "image": img_abs,
        "description": desc, "category": cat,
        "brand": {"@type": "Brand", "name": brand},
        "offers": {"@type": "Offer", "priceCurrency": CURRENCY.upper(), "price": price,
                   "availability": "https://schema.org/InStock", "url": page_url},
    })

    # Product images (auto-generated from the master) + related portraits (same collection).
    art_base = f"/static/gallery/art/{item_id}"
    related_html, rel_col_id, rel_col_title = "", "", "the Collection"
    try:
        fullcat = _j.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
        for col in fullcat.get("collections", []):
            col_ids = [i["id"] for sec in col.get("sections", []) for i in sec.get("items", []) if i.get("id")]
            if item_id in col_ids:
                rel_col_id = str(col.get("id") or "")
                rel_col_title = str(col.get("title") or "the Collection")
                k = col_ids.index(item_id)
                for rid in (col_ids[k + 1:] + col_ids[:k])[:4]:
                    ri = gallery_catalog.get(rid)
                    rt = str((ri or {}).get("title") or rid)
                    related_html += (f'<a class="relcard" href="/gallery/{_h.escape(rid)}">'
                                     f'<img src="/static/gallery/art/{_h.escape(rid)}-card.webp" '
                                     f"onerror=\"this.onerror=null;this.src='/static/gallery/art/{_h.escape(rid)}.png'\" "
                                     f'alt="{_h.escape(rt)}" loading="lazy" decoding="async">'
                                     f'<span>{_h.escape(rt)}</span></a>')
                break
    except Exception:  # noqa: BLE001
        related_html = ""
    _rel_head = (f'<a href="/collections/{_h.escape(rel_col_id)}">More from {_h.escape(rel_col_title)} &rarr;</a>'
                 if rel_col_id else f'More from {_h.escape(rel_col_title)}')
    related_section = (f'<section class="related"><h2>{_rel_head}</h2>'
                       f'<div class="relgrid">{related_html}</div></section>') if related_html else ""

    html = (_ITEM_PAGE
            .replace("[[TITLE]]", _h.escape(title))
            .replace("[[SUBJECT]]", _h.escape(subject))
            .replace("[[DESC]]", _h.escape(desc))
            .replace("[[URL]]", _h.escape(page_url))
            .replace("[[IMG]]", _h.escape(img_abs))
            .replace("[[ART]]", _h.escape(f"/static/gallery/art/{item_id}.png"))
            .replace("[[CLOSEUP]]", _h.escape(f"{art_base}-closeup.jpg"))
            .replace("[[LOUPE]]", _h.escape(f"{art_base}-loupe.jpg"))
            .replace("[[FRAMED]]", _h.escape(f"{art_base}-framed.jpg"))
            .replace("[[RELATEDSECTION]]", related_section)
            .replace("[[ABOUT]]", about_block)
            .replace("[[TRUSTNAV]]", _trust_nav())
            .replace("[[CAT]]", _h.escape(cat))
            .replace("[[BRAND]]", _h.escape(brand))
            .replace("[[SCRIPTUREBLOCK]]", scripture_block)
            .replace("[[PRICE]]", _h.escape(price))
            .replace("[[CUR]]", _h.escape(CURRENCY.upper()))
            .replace("[[PRINTS]]", prints_html)
            .replace("[[SOON]]", soon)
            .replace("[[WORDS]]", _h.escape(" · ".join(words.split())))
            .replace("[[LD]]", ld)
            .replace("[[BRANDREF]]", _j.dumps(brand_ref))
            .replace("[[ITEMJSON]]", _j.dumps(item_id))
            .replace("[[FAV]]", _fav_links(site_brand["fav"]))
            .replace("[[TRACKING]]", _tracking_scripts()))
    return HTMLResponse(html)


_COLLECTION_PAGE = '''<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
[[FAV]]
[[TRACKING]]
<title>[[TITLE]] &middot; [[BRAND]]</title>
<meta name="description" content="[[DESC]]">
<link rel="canonical" href="[[URL]]">
<meta property="og:type" content="website">
<meta property="og:site_name" content="[[BRAND]]">
<meta property="og:title" content="[[TITLE]]">
<meta property="og:description" content="[[DESC]]">
<meta property="og:image" content="[[IMG]]">
<meta property="og:url" content="[[URL]]">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="[[TITLE]]">
<meta name="twitter:description" content="[[DESC]]">
<meta name="twitter:image" content="[[IMG]]">
<script type="application/ld+json">[[LD]]</script>
<style>
 /* Same design tokens as /gallery (static/gallery.html) -- kept in sync by hand since
    one's a static file and the other's generated server-side, so they can't share a
    single source. If you change one, change the other. */
 :root{--paper:#faf8f3;--card:#fff;--ink:#2d261f;--muted:#7c7468;--navy:#2f3b52;
       --line:#e8e2d6;--gold:#b07a2f;
       --serif:"Iowan Old Style","Palatino Linotype",Georgia,serif;
       --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
 *{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
  font:16px/1.6 var(--sans)}
 a{color:var(--navy)}.wrap{max-width:1120px;margin:0 auto;padding:0 22px}
 header{display:flex;align-items:center;justify-content:space-between;padding:18px 0;border-bottom:1px solid var(--line)}
 header .bm{font-family:var(--serif);font-size:20px;font-weight:600;color:var(--navy);text-decoration:none}
 header a.back{font-size:14px;color:var(--muted);text-decoration:none}
 .hero{text-align:center;max-width:760px;margin:0 auto;padding:42px 0 8px}
 .eyebrow{font-size:12px;letter-spacing:.22em;text-transform:uppercase;color:var(--gold);font-weight:600}
 .hero h1{font-family:var(--serif);font-weight:600;font-size:34px;letter-spacing:-.02em;margin:0 0 6px;text-wrap:balance;color:var(--ink)}
 .hero .lead{font-family:var(--sans);font-size:15.5px;line-height:1.5;color:var(--muted);margin:0 auto 4px;max-width:600px}
 .grp{margin:34px 0 6px}
 .grp h2{font-family:var(--serif);font-weight:600;font-size:24px;color:var(--navy);margin:0 0 16px;border-bottom:1px solid var(--line);padding-bottom:8px}
 .cardgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:20px}
 @media(max-width:820px){.cardgrid{grid-template-columns:repeat(3,1fr)}}
 @media(max-width:560px){.cardgrid{grid-template-columns:repeat(2,1fr)}}
 .card{text-decoration:none;color:var(--ink)}
 .card img{width:100%;aspect-ratio:4/5;object-fit:cover;border-radius:8px;display:block;background:#0c1730;box-shadow:0 16px 30px -20px rgba(20,16,10,.55)}
 .card .ct{display:block;font-family:var(--serif);font-size:16px;margin-top:9px;text-align:center}
 .card .cs{display:block;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);text-align:center;margin-top:2px}
 .colnav{border-top:1px solid var(--line);margin-top:40px;padding-top:20px;text-align:center;font-size:14px}
 .colnav a{margin:0 8px;color:var(--navy);text-decoration:none}.colnav b{color:var(--muted);margin-right:6px}
 .personalize{border-top:1px solid var(--line);margin-top:40px;padding-top:30px;text-align:center}
 .personalize h2{font-family:var(--serif);font-weight:600;font-size:24px;color:var(--navy);margin:0 0 8px}
 .personalize p{color:var(--muted);font-size:15px;max-width:48em;margin:0 auto 18px}
 .personalize a.cta{display:inline-block;background:var(--navy);color:#fff;text-decoration:none;
   border-radius:10px;padding:13px 26px;font-size:15px;font-weight:600}
 .personalize a.cta:hover{background:#233a6b}
 .sets{border-top:1px solid var(--line);margin-top:44px;padding-top:30px}
 .sets .shdr{text-align:center;font-family:var(--serif);font-weight:600;font-size:26px;color:var(--navy);margin:0 0 4px}
 .sets .ssub{text-align:center;color:var(--muted);margin:0 auto 24px;max-width:44em}
 .setgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
 @media(max-width:820px){.setgrid{grid-template-columns:repeat(2,1fr)}}
 @media(max-width:520px){.setgrid{grid-template-columns:1fr}}
 .setcard{border:1px solid var(--line);border-radius:14px;background:var(--card);padding:18px 18px 20px;display:flex;flex-direction:column;position:relative}
 .setcard.flag{border-color:var(--gold);box-shadow:0 20px 40px -28px rgba(120,90,20,.5)}
 .setcard .sname{font-family:var(--serif);font-weight:600;font-size:19px;color:var(--ink);margin:0}
 .setcard .smeta{font-size:12.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:5px 0 12px}
 .setcard .sprice{font-family:var(--serif);font-size:27px;color:var(--navy)}
 .setcard .sprice s{font-size:16px;color:var(--muted);margin-left:8px;font-family:system-ui,sans-serif}
 .setcard .ssave{display:inline-block;background:#f3ecda;color:#8a6a1e;font-size:12px;font-weight:700;border-radius:999px;padding:3px 10px;margin:8px 0 0;align-self:flex-start}
 .setcard .sbadge{position:absolute;top:-11px;right:14px;background:var(--gold);color:#fff;font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;border-radius:999px;padding:3px 10px}
 .setcard .setbuy{margin-top:16px;width:100%;background:var(--navy);color:#fff;border:none;border-radius:10px;padding:12px;font-size:15px;font-weight:600;cursor:pointer}
 .setcard .setbuy:hover{background:#233a6b}.setcard .setbuy:disabled{opacity:.6;cursor:default}
 .seterr{color:#b0331f;font-size:13.5px;text-align:center;min-height:18px;margin-top:12px}
 footer{border-top:1px solid var(--line);margin-top:26px;padding:24px 0 60px;color:var(--muted);font-size:13.5px;text-align:center}
 footer nav{margin-bottom:8px}footer nav a{margin:0 6px;color:var(--muted);text-decoration:none}footer nav a:hover{color:var(--navy)}
</style></head><body>
<div class="wrap">
 <header><a class="bm" href="/gallery">[[BRAND]]</a><a class="back" href="/gallery">&larr; The Gallery</a></header>
 <div class="hero"><div class="eyebrow">[[EYEBROW]]</div><h1>[[TITLE]]</h1><p class="lead">[[BLURB]]</p></div>
 [[SECTIONS]]
 [[PERSONALIZE]]
 [[BUNDLES]]
 [[COLNAV]]
 <footer><nav>[[TRUSTNAV]]</nav><a href="/gallery">Browse the whole gallery &rarr;</a></footer>
</div>
<script>
var BRANDREF=[[BRANDREF]];
var SREF=((new URLSearchParams(location.search).get('ref')||'').replace(/[^A-Za-z0-9_-]/g,'').slice(0,40))||BRANDREF;
document.querySelectorAll('.setbuy').forEach(function(b){b.onclick=async function(){
 var o=b.textContent,e=document.getElementById('seterr');if(e)e.textContent='';
 b.disabled=true;b.textContent='Opening secure checkout\\u2026';
 try{var fd=new FormData();fd.append('bundle',b.dataset.bundle);fd.append('ref',SREF);
  var r=await fetch('/gallery/bundle/checkout',{method:'POST',body:fd});var d=await r.json();
  if(d.ok&&d.url){location.href=d.url;return;}
  if(e)e.textContent=(d.error==='payments_unconfigured')?"Checkout isn't available here yet.":"Couldn't start checkout — please try again.";
 }catch(_){if(e)e.textContent="Couldn't start checkout — please try again.";}
 b.disabled=false;b.textContent=o;};});
</script>
</body></html>'''


@app.api_route("/collections/{collection_id}", methods=["GET", "HEAD"], response_class=HTMLResponse)
def collection_page(collection_id: str, request: Request) -> HTMLResponse:
    """A crawlable landing page for one collection: hero + every section as a grid of
    item cards linking to the per-item pages. Brand-aware and gated by the same
    collection allowlist as the gallery, so a devotional brand can never surface a
    collection it hides. Strong internal-linking / SEO surface for category traffic."""
    import html as _h
    import json as _j
    if not GALLERY_ENABLED:
        raise HTTPException(status_code=404, detail="not_found")
    if collection_id == "sacred":   # retired collection (split into the nine) -> keep old links alive
        return RedirectResponse(url="/gallery", status_code=301)
    try:
        cat = _j.loads((STATIC_DIR / "gallery" / "catalog.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=404, detail="not_found")
    cols = cat.get("collections", [])
    col = next((c for c in cols if c.get("id") == collection_id), None)
    host = (request.headers.get("host") or "").lower()
    allow = _brand_collections(host, request.query_params.get("brand", ""))
    if col is None or (allow is not None and collection_id not in allow):
        raise HTTPException(status_code=404, detail="not_found")

    site_brand = _site_brand(brand_id=request.query_params.get("brand", ""), host=host)
    brand = site_brand["name"]
    base = _req_base(request)
    og_base = PUBLIC_BASE_URL.rstrip("/")
    page_url = f"{base}/collections/{collection_id}"
    title = str(col.get("title") or "Collection")
    blurb = str(col.get("blurb") or "").strip()

    # Sections -> item cards (only items whose display art actually exists).
    sections_html, list_items, hero_img, n = "", [], "", 0
    for sec in col.get("sections", []):
        cards = ""
        for it in sec.get("items", []):
            iid = it.get("id")
            if not iid or gallery_catalog.art_path(iid) is None:
                continue
            n += 1
            it_title = str(it.get("title") or iid)
            it_subj = str(it.get("subject") or "").strip()
            art = f"/static/gallery/art/{_h.escape(iid)}-card.webp"
            art_png = f"/static/gallery/art/{_h.escape(iid)}.png"
            if not hero_img:
                hero_img = f"{og_base}/static/gallery/art/{iid}.png"
            subj_html = f'<span class="cs">{_h.escape(it_subj)}</span>' if it_subj else ""
            cards += (f'<a class="card" href="/gallery/{_h.escape(iid)}">'
                      f'<img src="{art}" onerror="this.onerror=null;this.src=\'{art_png}\'" '
                      f'alt="{_h.escape(it_title)} &mdash; word portrait" loading="lazy" decoding="async">'
                      f'<span class="ct">{_h.escape(it_title)}</span>{subj_html}</a>')
            list_items.append({"@type": "ListItem", "position": n,
                               "url": f"{base}/gallery/{iid}", "name": it_title})
        if cards:
            _st = str(sec.get("title") or "").strip()   # flat (single-section) collections carry no section title
            _h2 = f'<h2>{_h.escape(_st)}</h2>' if _st else ''
            sections_html += f'<section class="grp">{_h2}<div class="cardgrid">{cards}</div></section>'
    if n == 0:
        raise HTTPException(status_code=404, detail="not_found")

    # Cross-links to the brand's OTHER collections (brand-filtered).
    others = [c for c in cols if c.get("id") != collection_id
              and (allow is None or c.get("id") in allow)]
    colnav = ""
    if others:
        links = "".join(f'<a href="/collections/{_h.escape(c.get("id"))}">{_h.escape(str(c.get("title") or ""))}</a>'
                        for c in others)
        colnav = f'<nav class="colnav"><b>More collections:</b>{links}</nav>'

    # The secular Santa collection is personalizable -- a catalog of source photos
    # (static/choose-santa.html) feeds into the normal studio's upload path, so a
    # visitor who'd rather have their OWN wording/name woven in can do that instead
    # of just buying one of the five fixed renders above. Only this one collection;
    # the devotional christmas collection has no equivalent personalizable catalog.
    personalize_html = ""
    if collection_id == "santa-claus":
        personalize_html = (
            '<section class="personalize"><h2>Want to make one your own?</h2>'
            '<p>Pick one of these same Santas and personalize it — your own words, '
            'a name, a message, your choice of colors — instead of the fixed designs above.</p>'
            '<a class="cta" href="/static/choose-santa.html">Choose a Santa to personalize &rarr;</a>'
            '</section>')

    # Curated sets for this collection (whole-collection flagship first, then sections).
    bundles = _gallery_bundles_for(collection_id)
    bundles_html = ""
    if bundles:
        cards = ""
        for bd in bundles:
            flag = " flag" if bd["complete"] else ""
            badge = '<span class="sbadge">Best value</span>' if bd["complete"] else ""
            strike = (f'<s>${bd["individual_cents"]/100:.0f}</s>'
                      if bd["save_cents"] > 0 else "")
            save = (f'<span class="ssave">Save ${bd["save_cents"]/100:.0f}</span>'
                    if bd["save_cents"] > 0 else "")
            cards += (f'<div class="setcard{flag}">{badge}'
                      f'<p class="sname">{_h.escape(bd["title"])}</p>'
                      f'<div class="smeta">{bd["n"]} digital portraits</div>'
                      f'<div class="sprice">${bd["price_cents"]/100:.0f} {strike}</div>{save}'
                      f'<button class="setbuy" data-bundle="{_h.escape(bd["id"])}">Get the set</button></div>')
        bundles_html = (f'<section class="sets"><h2 class="shdr">Save with a collection set</h2>'
                        f'<p class="ssub">Buy a whole theme as instant digital downloads &mdash; every portrait, '
                        f'no watermark, at one discounted price.</p>'
                        f'<div class="setgrid">{cards}</div><div class="seterr" id="seterr"></div></section>')

    desc = (f"{title} — {blurb}" if blurb else title)[:300]
    ld = _j.dumps({
        "@context": "https://schema.org", "@type": "CollectionPage",
        "name": title, "description": desc, "url": page_url,
        "isPartOf": {"@type": "WebSite", "name": brand, "url": base + "/"},
        "mainEntity": {"@type": "ItemList", "numberOfItems": n, "itemListElement": list_items},
    })
    if not hero_img:
        hero_img = f"{og_base}/static/gallery/art/jesus-good-shepherd.png"

    html = (_COLLECTION_PAGE
            .replace("[[SECTIONS]]", sections_html)
            .replace("[[PERSONALIZE]]", personalize_html)
            .replace("[[BUNDLES]]", bundles_html)
            .replace("[[BRANDREF]]", _j.dumps("faithinwords" if "faithinwords" in host else "gallery"))
            .replace("[[COLNAV]]", colnav)
            .replace("[[TRUSTNAV]]", _trust_nav())
            .replace("[[TITLE]]", _h.escape(title))
            .replace("[[DESC]]", _h.escape(desc))
            .replace("[[URL]]", _h.escape(page_url))
            .replace("[[IMG]]", _h.escape(hero_img))
            .replace("[[EYEBROW]]", _h.escape(brand if brand != "Typortrait" else "The Gallery"))
            .replace("[[BLURB]]", _h.escape(blurb))
            .replace("[[LD]]", ld)
            .replace("[[BRAND]]", _h.escape(brand))
            .replace("[[FAV]]", _fav_links(site_brand["fav"]))
            .replace("[[TRACKING]]", _tracking_scripts()))
    return HTMLResponse(html)


_GUIDE_PAGE = '''<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
[[FAV]]
<title>[[TITLE]]</title>
<meta name="description" content="[[DESC]]">
<link rel="canonical" href="[[URL]]">
<meta property="og:type" content="website"><meta property="og:site_name" content="[[BRAND]]">
<meta property="og:title" content="[[H1]]"><meta property="og:description" content="[[DESC]]">
<meta property="og:image" content="[[IMG]]"><meta property="og:url" content="[[URL]]">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="[[H1]]">
<meta name="twitter:description" content="[[DESC]]"><meta name="twitter:image" content="[[IMG]]">
<script type="application/ld+json">[[LD]]</script>
<style>
 /* Same design tokens as /gallery and /collections/* -- kept in sync by hand, see the
    note on _COLLECTION_PAGE. If you change one, change all three. */
 :root{--paper:#faf8f3;--card:#fff;--ink:#2d261f;--muted:#7c7468;--navy:#2f3b52;
       --line:#e8e2d6;--gold:#b07a2f;
       --serif:"Iowan Old Style","Palatino Linotype",Georgia,serif;
       --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
 *{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 var(--sans)}
 a{color:var(--navy)}.wrap{max-width:1080px;margin:0 auto;padding:0 22px}
 header{display:flex;align-items:center;justify-content:space-between;padding:18px 0;border-bottom:1px solid var(--line)}
 header .bm{font-family:var(--serif);font-size:20px;font-weight:600;color:var(--navy);text-decoration:none}
 header a.back{font-size:14px;color:var(--muted);text-decoration:none}
 .hero{max-width:70ch;margin:0 auto;padding:40px 0 6px}
 .eyebrow{font-size:12px;letter-spacing:.22em;text-transform:uppercase;color:var(--gold);font-weight:600}
 .hero h1{font-family:var(--serif);font-weight:600;font-size:clamp(28px,4vw,42px);margin:10px 0 12px;text-wrap:balance;color:var(--ink)}
 .hero .intro p{font-size:17.5px;line-height:1.66;color:#3a342a;margin:0 0 12px}.hero .intro b{color:var(--navy)}
 .cardgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;margin:26px 0 6px}
 @media(max-width:820px){.cardgrid{grid-template-columns:repeat(3,1fr)}}
 @media(max-width:560px){.cardgrid{grid-template-columns:repeat(2,1fr)}}
 .card{text-decoration:none;color:var(--ink)}
 .card img{width:100%;aspect-ratio:4/5;object-fit:cover;border-radius:8px;display:block;background:#0c1730;box-shadow:0 16px 30px -20px rgba(20,16,10,.55)}
 .card .ct{display:block;font-family:var(--serif);font-size:16px;margin-top:9px;text-align:center}
 .card .cs{display:block;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);text-align:center;margin-top:2px}
 .more{border-top:1px solid var(--line);margin-top:40px;padding-top:20px;text-align:center;font-size:14px}
 .more b{color:var(--muted);margin-right:6px}.more a{margin:0 8px;color:var(--navy);text-decoration:none}
 footer{border-top:1px solid var(--line);margin-top:26px;padding:24px 0 60px;color:var(--muted);font-size:13.5px;text-align:center}
 footer nav{margin-bottom:8px}footer nav a{margin:0 6px;color:var(--muted);text-decoration:none}footer nav a:hover{color:var(--navy)}
</style></head><body>
<div class="wrap">
 <header><a class="bm" href="/gallery">[[BRAND]]</a><a class="back" href="/gallery">&larr; The Gallery</a></header>
 <div class="hero"><div class="eyebrow">[[EYEBROW]]</div><h1>[[H1]]</h1><div class="intro">[[INTRO]]</div></div>
 <div class="cardgrid">[[CARDS]]</div>
 [[MORE]]
 <footer><nav>[[TRUSTNAV]]</nav><a href="/gallery">Browse the whole gallery &rarr;</a></footer>
</div></body></html>'''


@app.api_route("/guides/{slug}", methods=["GET", "HEAD"], response_class=HTMLResponse)
def guide_page(slug: str, request: Request) -> HTMLResponse:
    """An editorial intent/gift landing page: a curated set of portraits with a
    voice-led intro. Crawlable, schema-rich; the SEO/GEO discovery engine."""
    import html as _h
    import json as _j
    if not GALLERY_ENABLED:
        raise HTTPException(status_code=404, detail="not_found")
    g = gallery_content.GUIDES.get(slug)
    if not g:
        raise HTTPException(status_code=404, detail="not_found")
    base = _req_base(request)
    og_base = PUBLIC_BASE_URL.rstrip("/")
    page_url = f"{base}/guides/{slug}"
    host = (request.headers.get("host") or "").lower()
    site_brand = _site_brand(brand_id=request.query_params.get("brand", ""), host=host)
    brand = site_brand["name"]

    cards, list_items, hero_img, n = "", [], "", 0
    for iid in g["items"]:
        it = gallery_catalog.get(iid)
        if not it or gallery_catalog.art_path(iid) is None:
            continue
        n += 1
        it_title = str(it.get("title") or iid)
        it_subj = str(it.get("subject") or "").strip()
        webp = f"/static/gallery/art/{_h.escape(iid)}-card.webp"
        png = f"/static/gallery/art/{_h.escape(iid)}.png"
        if not hero_img:
            hero_img = f"{og_base}/static/gallery/art/{iid}.png"
        subj = f'<span class="cs">{_h.escape(it_subj)}</span>' if it_subj else ""
        cards += (f'<a class="card" href="/gallery/{_h.escape(iid)}">'
                  f'<img src="{webp}" onerror="this.onerror=null;this.src=\'{png}\'" '
                  f'alt="{_h.escape(it_title)} &mdash; word portrait" loading="lazy" decoding="async">'
                  f'<span class="ct">{_h.escape(it_title)}</span>{subj}</a>')
        list_items.append({"@type": "ListItem", "position": n,
                           "url": f"{base}/gallery/{iid}", "name": it_title})
    if n == 0:
        raise HTTPException(status_code=404, detail="not_found")

    others = [(s, gg) for s, gg in gallery_content.GUIDES.items() if s != slug]
    more = ""
    if others:
        links = "".join(f'<a href="/guides/{_h.escape(s)}">{_h.escape(gg["h1"])}</a>' for s, gg in others)
        more = f'<nav class="more"><b>More guides:</b>{links}</nav>'

    ld = _j.dumps({
        "@context": "https://schema.org", "@type": "CollectionPage",
        "name": g["h1"], "description": g["meta"], "url": page_url,
        "isPartOf": {"@type": "WebSite", "name": brand, "url": base + "/"},
        "mainEntity": {"@type": "ItemList", "numberOfItems": n, "itemListElement": list_items},
    })
    html = (_GUIDE_PAGE
            .replace("[[INTRO]]", g["intro"])
            .replace("[[CARDS]]", cards)
            .replace("[[MORE]]", more)
            .replace("[[TRUSTNAV]]", _trust_nav())
            .replace("[[TITLE]]", _h.escape(g["title"]))
            .replace("[[DESC]]", _h.escape(g["meta"]))
            .replace("[[URL]]", _h.escape(page_url))
            .replace("[[IMG]]", _h.escape(hero_img or f"{og_base}/static/gallery/art/jesus-good-shepherd.png"))
            .replace("[[EYEBROW]]", _h.escape(g["eyebrow"]))
            .replace("[[H1]]", _h.escape(g["h1"]))
            .replace("[[LD]]", ld)
            .replace("[[BRAND]]", _h.escape(brand))
            .replace("[[FAV]]", _fav_links(site_brand["fav"]))
            .replace("[[TRACKING]]", _tracking_scripts()))
    return HTMLResponse(html)


# Max image pairs shown on one /examples/<slug> page (2026-09-04) -- a 4th (or, for
# dog-portraits, 5th-7th) card dangles alone on its own row on a typical desktop grid
# of minmax(270px,1fr) columns. Capping to a clean single row keeps every category
# page looking finished regardless of how many pairs are actually rendered on disk.
_EXAMPLES_GRID_CAP = 3


def _examples_pair_ready(ex_dir, iid: str) -> bool:
    """True once ALL FOUR files for one /examples image id exist: the full-resolution
    before/after (still used by the "View detail" link, the "Look closer" zoomed crop,
    and as the source for any future card regeneration) and the compressed -card.jpg
    pair the page actually displays (ops/render-examples.sh generates all four
    together). Requiring all four -- not just the two full-res files, as an earlier
    version of this check did -- means a page never tries to serve a -card.jpg that
    doesn't exist yet if code ships before the batch script has backfilled cards for
    already-rendered images."""
    return (ex_dir / f"{iid}-before.jpg").exists() and (ex_dir / f"{iid}-after.png").exists() \
        and (ex_dir / f"{iid}-before-card.jpg").exists() and (ex_dir / f"{iid}-after-card.jpg").exists()


# Simple line-icon set for the "rich" /examples template (2026-09-04). Hand-authored
# inline SVG, not fetched from an icon library -- consistent stroke style, 24x24,
# `currentColor` so each usage site controls its own color via CSS.
_RICH_ICONS = {
    "gift": '<rect x="3" y="9" width="18" height="11" rx="1.5"/><path d="M3 13h18"/>'
            '<path d="M12 9v11"/><path d="M12 9c-2-4-7-4-7-1 0 1.5 2 1 7 1Z"/>'
            '<path d="M12 9c2-4 7-4 7-1 0 1.5-2 1-7 1Z"/>',
    "heart": '<path d="M12 20.5S3 14.8 3 8.9C3 5.8 5.4 4 7.8 4c1.7 0 3.3.9 4.2 2.4'
             'C13 4.9 14.6 4 16.2 4 18.6 4 21 5.8 21 8.9c0 5.9-9 11.6-9 11.6Z"/>',
    "shield": '<path d="M12 3l7 3v6c0 4.5-3 7.6-7 9-4-1.4-7-4.5-7-9V6l7-3Z"/><path d="M9 12l2 2 4-4.5"/>',
    "baby": '<rect x="9" y="8" width="6" height="12" rx="2"/><rect x="10" y="4" width="4" height="4" rx="1"/>'
            '<path d="M9 12h6"/>',
    "crib": '<rect x="4" y="7" width="16" height="9" rx="1.5"/><path d="M7 16v3M17 16v3"/>'
            '<path d="M4 11h16"/><path d="M12 3v4"/><circle cx="12" cy="2.5" r=".8" fill="currentColor" stroke="none"/>',
    "cake": '<rect x="4" y="12" width="16" height="8" rx="1.5"/><path d="M4 16h16"/>'
            '<path d="M9 12V9M12 12V9M15 12V9"/>'
            '<path d="M9 6.5c0-1 .8-1.2.8-2S9 3 9 3M12 6.5c0-1 .8-1.2.8-2S12 3 12 3M15 6.5c0-1 .8-1.2.8-2S15 3 15 3"/>',
    "siblings": '<circle cx="8.5" cy="7" r="2.5"/><path d="M3.5 20v-2a5 5 0 0 1 10 0v2"/>'
                '<circle cx="17" cy="9" r="2"/><path d="M13.5 20v-1.5a4 4 0 0 1 7 0V20"/>',
    "grad": '<path d="M2 9l10-4 10 4-10 4-10-4Z"/><path d="M6 11v4c0 1.5 2.7 3 6 3s6-1.5 6-3v-4"/><path d="M20 9v6"/>',
    "star": '<path d="M12 3l2.6 5.9 6.4.6-4.8 4.3 1.4 6.2L12 16.9 6.4 20l1.4-6.2-4.8-4.3 6.4-.6L12 3Z"/>',
    "sun": '<circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v3M12 18.5v3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1'
           'M2.5 12h3M18.5 12h3M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"/>',
    "ring": '<circle cx="9" cy="14" r="4.3"/><circle cx="15" cy="14" r="4.3"/><path d="M10 9.5l2-5 2 5"/>',
    "home": '<path d="M4 11l8-7 8 7"/><path d="M6 10v9a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1v-9"/><path d="M10 20v-6h4v6"/>',
    "paw": '<circle cx="7" cy="9" r="1.8"/><circle cx="12" cy="6.5" r="1.8"/><circle cx="17" cy="9" r="1.8"/>'
           '<path d="M12 12c-3.2 0-5.5 2.1-5.5 4.6 0 1.9 1.6 2.9 3.3 2.4.9-.3 1.5-.8 2.2-.8s1.3.5 2.2.8'
           'c1.7.5 3.3-.5 3.3-2.4 0-2.5-2.3-4.6-5.5-4.6Z"/>',
}


def _rich_icon(key: str) -> str:
    body = _RICH_ICONS.get(key, "")
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>')


def _rich_examples_html(cat: dict, pairs: list, site: dict, page_url: str,
                        hero_img: str, slug: str, base: str, host: str) -> str:
    """The editorial /examples template (2026-09-04) -- hero, before/after cards with
    real captions and word tags, a zoomed 'look closer' detail section, a stage-icon
    row, and a closing CTA. Reuses the site's actual design tokens (navy/paper/ink,
    self-hosted Inter) rather than inventing a new visual language. No fabricated
    testimonial -- every image on this page is a synthetic/stock photo, not a real
    customer, so a quote attributed to a "happy customer" would be a fake testimonial
    on a real business site. Opt-in per category via cat["template"] == "rich"; every
    other category keeps the simpler default template."""
    import html as _h
    import json as _j

    by_id = {img["id"]: img for img in cat["images"]}
    hero = by_id.get(cat.get("hero_id", ""))
    detail = by_id.get(cat.get("detail_id", ""))

    cards = ""
    for img in pairs:
        iid = _h.escape(img["id"])
        label = _h.escape(img["label"])
        caption = _h.escape(img.get("caption") or img["label"])
        words_disp = " &middot; ".join(
            _h.escape(w.strip()) for w in img.get("words", "").split(",") if w.strip())
        cards += (
            f'<figure class="pair">'
            f'<div class="slide" role="slider" tabindex="0" aria-label="Drag to compare {label}" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">'
            f'<img class="after" src="/static/examples/{slug}/{iid}-after-card.jpg" alt="{label}" loading="lazy" decoding="async">'
            f'<img class="before" src="/static/examples/{slug}/{iid}-before-card.jpg" alt="Original source photo for {label}" loading="lazy" decoding="async" style="clip-path:inset(0 50% 0 0)">'
            f'<div class="handle" style="left:50%"><span class="grip">&#8596;</span></div>'
            f'<span class="tag tag-l">Photo</span><span class="tag tag-r">{_h.escape(site["name"])}</span>'
            f'<a class="viewdetail" href="/static/examples/{slug}/{iid}-after.png" target="_blank" rel="noopener" '
            f'aria-label="View full-size image of {label}">&#128269; View detail</a>'
            f'</div>'
            f'<figcaption><b>{caption}</b><span class="tags">{words_disp}</span></figcaption>'
            f'</figure>'
        )

    features_html = "".join(
        f'<div class="feat"><span class="ico">{_rich_icon(k)}</span><span>{_h.escape(t)}</span></div>'
        for k, t in cat.get("features", []))
    stages_html = "".join(
        f'<div class="stage"><span class="ico">{_rich_icon(k)}</span><span>{_h.escape(t)}</span></div>'
        for k, t in cat.get("stages", []))

    faq_html = "".join(
        f'<div class="qa"><h3>{_h.escape(q)}</h3><p>{_h.escape(a)}</p></div>'
        for q, a in cat.get("faq", []))
    faq_ld = [{"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": a}}
              for q, a in cat.get("faq", [])]
    list_items = [{"@type": "ListItem", "position": i + 1, "name": img.get("caption") or img["label"]}
                  for i, img in enumerate(pairs)]

    # Same logic as the simple template: carry ?brand= into cross-links only when this
    # host's own Host header wouldn't naturally resolve to this brand on its own.
    _host_only_brand = _site_brand(host=host)["fav"]
    _qs = f"?brand={cat['brand']}" if _host_only_brand != cat["brand"] else ""

    more_links = ""
    for oslug, ocat in examples_content.EXAMPLES.items():
        if oslug == slug or ocat["brand"] != cat["brand"]:
            continue
        oex_dir = STATIC_DIR / "examples" / oslug
        oready = any(_examples_pair_ready(oex_dir, img["id"]) for img in ocat["images"])
        if not oready:
            continue
        more_links += f'<a href="/examples/{_h.escape(oslug)}{_qs}">{_h.escape(ocat.get("nav_label", ocat["h1"]))}</a>'
    more_html = f'<nav class="more"><b>More examples:</b>{more_links}</nav>' if more_links else ""

    ld = _j.dumps({
        "@context": "https://schema.org",
        "@graph": [
            {"@type": "CollectionPage", "name": cat["h1"], "description": cat["meta"],
             "url": page_url, "isPartOf": {"@type": "WebSite", "name": site["name"], "url": base + "/"},
             "mainEntity": {"@type": "ItemList", "numberOfItems": len(pairs), "itemListElement": list_items}},
            {"@type": "FAQPage", "mainEntity": faq_ld},
        ],
    })

    # Hero uses the compressed card (plenty sharp at its actual display width, and it's
    # the single biggest image on the page). The detail/"look closer" crop deliberately
    # keeps the FULL-res file -- that section CSS-zooms scale(1.7) into a crop of it
    # specifically to show fine typography detail, which the 800px card doesn't have.
    hero_after = f'/static/examples/{slug}/{_h.escape(hero["id"])}-after-card.jpg' if hero else ""
    detail_after = f'/static/examples/{slug}/{_h.escape(detail["id"])}-after.png' if detail else ""

    return f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{_fav_links(site["fav"])}
<title>{_h.escape(cat['title'])}</title>
<meta name="description" content="{_h.escape(cat['meta'])}">
<link rel="canonical" href="{_h.escape(page_url)}">
<meta property="og:type" content="website">
<meta property="og:title" content="{_h.escape(cat['h1'])}">
<meta property="og:description" content="{_h.escape(cat['meta'])}">
<meta property="og:url" content="{_h.escape(page_url)}">
{f'<meta property="og:image" content="{_h.escape(hero_img)}">' if hero_img else ''}
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{_h.escape(cat['h1'])}">
<meta name="twitter:description" content="{_h.escape(cat['meta'])}">
{f'<meta name="twitter:image" content="{_h.escape(hero_img)}">' if hero_img else ''}
<script type="application/ld+json">{ld}</script>
<style>
  @font-face{{font-family:'Inter';font-style:normal;font-weight:100 900;font-display:swap;
    src:url('/static/fonts/InterVariable.woff2') format('woff2')}}
  @font-face{{font-family:'Inter';font-style:italic;font-weight:100 900;font-display:swap;
    src:url('/static/fonts/InterVariable-Italic.woff2') format('woff2')}}
  :root{{color-scheme:light;--navy:#0d1b3a;--ink:#1d1d1f;--paper:#f8f6f3;--card:#fff;
    --muted:#6f6a66;--line:#ded8d2;--soft:#f3f1ee;--radius:28px}}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--paper);color:var(--ink);font-family:'Inter',-apple-system,sans-serif;
    -webkit-font-smoothing:antialiased}}
  .wrap{{max-width:1180px;margin:0 auto;padding:0 28px}}
  nav.top{{display:flex;align-items:center;justify-content:space-between;padding:22px 28px;
    max-width:1180px;margin:0 auto}}
  .brand{{font-size:20px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:var(--navy);
    text-decoration:none;display:flex;align-items:center;gap:8px}}
  .brand-ico{{width:20px;height:20px;color:var(--navy);flex:none}}
  .brand-ico svg{{width:100%;height:100%}}
  .navcta{{background:var(--navy);color:#fff;text-decoration:none;font-weight:600;font-size:14px;
    padding:11px 20px;border-radius:20px}}
  .navcta:hover{{opacity:.9}}
  .hero{{display:grid;grid-template-columns:1fr 1fr;gap:48px;align-items:center;padding:20px 28px 56px;
    max-width:1180px;margin:0 auto}}
  @media(max-width:820px){{.hero{{grid-template-columns:1fr;gap:28px;padding:16px 20px 40px}}
    .hero-image{{order:-1}}}}
  .eyebrow{{font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--navy);
    opacity:.75;margin-bottom:10px}}
  h1{{font-size:clamp(30px,3.4vw,44px);line-height:1.15;margin:0 0 18px;color:var(--navy);text-wrap:balance}}
  .subhead{{font-size:16.5px;line-height:1.6;color:var(--muted);max-width:52ch;margin:0 0 26px}}
  .hero-ctas{{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:30px}}
  .cta-primary{{background:var(--navy);color:#fff;text-decoration:none;font-weight:700;font-size:15px;
    padding:15px 24px;border-radius:12px;display:inline-block}}
  .cta-primary:hover{{opacity:.92}}
  .cta-secondary{{background:#fff;color:var(--navy);text-decoration:none;font-weight:700;font-size:15px;
    padding:15px 24px;border-radius:12px;border:1px solid var(--line);display:inline-flex;align-items:center;gap:8px}}
  .mini-features{{display:flex;flex-wrap:wrap;gap:22px}}
  .feat{{display:flex;align-items:center;gap:9px;font-size:13px;color:var(--muted);max-width:170px}}
  .feat .ico{{flex:none;width:26px;height:26px;color:var(--navy)}}
  .feat .ico svg{{width:100%;height:100%}}
  .hero-image{{position:relative}}
  .hero-image img{{width:100%;border-radius:var(--radius);display:block;box-shadow:0 12px 40px rgba(13,27,58,.14)}}
  .hero-note{{position:absolute;top:-6px;right:-14px;font-style:italic;font-weight:600;font-size:15px;
    color:#fff;text-shadow:0 1px 6px rgba(0,0,0,.55);line-height:1.5;transform:rotate(2deg);
    max-width:150px;display:none}}
  @media(min-width:860px){{.hero-note{{display:block}}}}
  .grid-section{{padding:8px 28px 8px;max-width:1180px;margin:0 auto}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:26px}}
  .pair{{margin:0}}
  .slide{{position:relative;aspect-ratio:4/5;overflow:hidden;border-radius:20px;background:#111;
    cursor:ew-resize;touch-action:none;-webkit-user-select:none;user-select:none}}
  .slide img{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;
    -webkit-user-drag:none;pointer-events:none}}
  .handle{{position:absolute;top:0;bottom:0;width:2px;background:rgba(255,255,255,.92);
    box-shadow:0 0 0 1px rgba(0,0,0,.18);transform:translateX(-1px);pointer-events:none;z-index:2}}
  .grip{{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:38px;height:38px;
    border-radius:50%;background:#fff;box-shadow:0 2px 10px rgba(0,0,0,.28);display:flex;
    align-items:center;justify-content:center;color:var(--navy);font-size:16px;font-weight:700;line-height:1}}
  .tag{{position:absolute;top:12px;font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;
    color:#fff;background:rgba(0,0,0,.5);padding:4px 10px;border-radius:20px;pointer-events:none}}
  .tag-l{{left:12px}} .tag-r{{right:12px}}
  .viewdetail{{position:absolute;right:12px;bottom:14px;font-size:12px;font-weight:600;color:#fff;
    background:rgba(0,0,0,.55);padding:7px 13px;border-radius:20px;text-decoration:none;z-index:3}}
  .viewdetail:hover{{background:rgba(0,0,0,.75)}}
  figcaption{{padding-top:14px;font-size:14px}}
  figcaption b{{display:block;color:var(--navy);font-weight:700;margin-bottom:5px;letter-spacing:.02em}}
  figcaption .tags{{display:block;color:var(--muted);font-size:12px;letter-spacing:.02em;line-height:1.6}}
  .soon{{color:var(--muted);font-style:italic;margin:0 0 20px}}
  .detail-section{{display:grid;grid-template-columns:1.1fr 1fr;gap:0;align-items:stretch;margin:64px 0 8px;
    background:var(--soft);border-radius:var(--radius);overflow:hidden}}
  .detail-crop{{position:relative;min-height:340px;overflow:hidden}}
  .detail-crop img{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:50% 22%;
    transform:scale(1.7)}}
  .detail-arrow{{position:absolute;left:16px;top:16px;font-style:italic;font-weight:600;font-size:14px;
    color:#fff;text-shadow:0 1px 6px rgba(0,0,0,.5);line-height:1.5;max-width:130px}}
  .detail-text{{padding:44px 44px}}
  .detail-text h2{{font-size:clamp(22px,2.4vw,30px);color:var(--navy);line-height:1.25;margin:0 0 14px}}
  .detail-text p{{color:var(--muted);font-size:15px;line-height:1.6;margin:0 0 24px;max-width:46ch}}
  @media(max-width:820px){{.detail-section{{grid-template-columns:1fr}} .detail-crop{{min-height:260px}}}}
  .stages{{padding:56px 28px 12px;max-width:1180px;margin:0 auto}}
  .stages-eyebrow{{font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
    color:var(--navy);opacity:.75;margin-bottom:22px}}
  .stages-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:22px}}
  .stage{{display:flex;flex-direction:column;align-items:flex-start;gap:10px;font-size:13.5px;font-weight:600;
    color:var(--ink)}}
  .stage .ico{{width:44px;height:44px;border-radius:50%;background:var(--soft);color:var(--navy);
    display:flex;align-items:center;justify-content:center}}
  .stage .ico svg{{width:22px;height:22px}}
  .closing{{max-width:1180px;margin:56px auto 0;background:var(--navy);border-radius:var(--radius);
    padding:52px 44px;color:#fff}}
  .closing h2{{font-size:clamp(22px,2.6vw,30px);margin:0 0 10px;max-width:20ch}}
  .closing p{{color:#c9d0de;font-size:15.5px;margin:0 0 24px}}
  .closing .cta-primary{{background:#fff;color:var(--navy)}}
  .more{{margin:36px 28px 0;max-width:1180px;margin-left:auto;margin-right:auto;font-size:14px;
    display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}}
  .more b{{color:var(--ink);font-weight:700}}
  .more a{{color:var(--navy);text-decoration:none}}
  .more a:hover{{text-decoration:underline}}
  .faq{{max-width:1180px;margin:44px auto 80px;padding:32px 28px 0;border-top:1px solid var(--line)}}
  .qa{{margin:0 0 20px}}
  .qa h3{{font-size:16px;margin:0 0 4px;color:var(--navy)}}
  .qa p{{margin:0;color:var(--muted)}}
  @media(max-width:640px){{
    .wrap{{padding:0 20px}}
    nav.top{{padding:16px 20px;flex-wrap:wrap;gap:10px}}
    .brand{{font-size:18px}}
    .navcta{{font-size:13px;padding:10px 16px}}
    h1{{font-size:clamp(26px,7vw,34px)}}
    .subhead{{font-size:15px}}
    .grid-section,.stages{{padding-left:20px;padding-right:20px}}
    .grid{{gap:20px}}
    .detail-text{{padding:30px 22px}}
    .detail-text h2{{font-size:22px}}
    .closing{{padding:36px 24px}}
    .more,.faq{{padding-left:20px;padding-right:20px}}
  }}
</style>
</head><body>
<nav class="top"><a class="brand" href="/"><span class="brand-ico">{_rich_icon('paw' if cat['brand'] == 'pawsinwords' else 'heart')}</span>{_h.escape(site['name'])}</a><a class="navcta" href="/">Create Your Portrait</a></nav>

<section class="hero">
  <div class="hero-text">
    <div class="eyebrow">{_h.escape(cat['eyebrow'])}</div>
    <h1>{cat['h1']}</h1>
    <p class="subhead">{_h.escape(cat.get('subhead', ''))}</p>
    <div class="hero-ctas">
      <a class="cta-primary" href="/">Create Their Typortrait &rarr;</a>
      <a class="cta-secondary" href="#examples">See examples below</a>
    </div>
    <div class="mini-features">{features_html}</div>
  </div>
  <div class="hero-image">
    {f'<img src="{hero_after}" alt="{_h.escape(hero.get("label",""))}">' if hero_after else ''}
    <div class="hero-note">{cat.get('hero_note', '')}</div>
  </div>
</section>

<section class="grid-section" id="examples">
  {'' if pairs else '<p class="soon">More examples for this category are on the way.</p>'}
  <div class="grid">{cards}</div>
</section>

{f'''<section class="detail-section">
  <div class="detail-crop"><img src="{detail_after}" alt="{_h.escape(detail.get("label","")) if detail else ""}">
    <div class="detail-arrow">Look closer. Every detail is made from words.</div>
  </div>
  <div class="detail-text">
    <h2>{cat.get('detail_head','')}</h2>
    <p>{_h.escape(cat.get('detail_sub',''))}</p>
    <a class="cta-primary" href="/">Create Their Typortrait &rarr;</a>
  </div>
</section>''' if detail_after else ''}

{f'''<section class="stages">
  <div class="stages-eyebrow">{_h.escape(cat.get('stages_label', 'Perfect for every occasion'))}</div>
  <div class="stages-grid">{stages_html}</div>
</section>''' if stages_html else ''}

<section class="closing">
  <h2>{_h.escape(cat.get('closing_head',''))}</h2>
  <p>{_h.escape(cat.get('closing_sub',''))}</p>
  <a class="cta-primary" href="/">Create Their Typortrait &rarr;</a>
</section>

{more_html}
<div class="faq">{faq_html}</div>
<script>
// Drag-to-compare, ported from the homepage's own proven slider (static/index.html's
// #cmpHandle) rather than the earlier <input type="range" opacity:0> overlay hack,
// which iOS Safari can't drag from anywhere -- it only recognizes a grab starting
// exactly on the native thumb, which is invisible here. Pointer Events + touch-
// action:none on .slide work reliably across mouse, touch and pen. The whole card is
// the drag target (not just a thin handle), more forgiving on a touchscreen; a
// pointerdown on the "View detail" link is explicitly excluded so it still opens
// normally instead of being swallowed by the drag.
(function(){{
  document.querySelectorAll('.slide').forEach(function(slide){{
    var before = slide.querySelector('.before');
    var handle = slide.querySelector('.handle');
    if(!before || !handle) return;
    var dragging = false;
    function setPct(p){{
      p = Math.max(2, Math.min(98, p));
      before.style.clipPath = 'inset(0 ' + (100 - p) + '% 0 0)';
      handle.style.left = p + '%';
      slide.setAttribute('aria-valuenow', Math.round(p));
    }}
    function fromX(x){{
      var r = slide.getBoundingClientRect();
      if(r.width) setPct((x - r.left) / r.width * 100);
    }}
    slide.addEventListener('pointerdown', function(e){{
      if(e.target.closest('.viewdetail')) return;
      dragging = true;
      try{{ slide.setPointerCapture(e.pointerId); }}catch(_){{}}
      fromX(e.clientX);
      e.preventDefault();
    }});
    slide.addEventListener('pointermove', function(e){{ if(dragging) fromX(e.clientX); }});
    slide.addEventListener('pointerup', function(){{ dragging = false; }});
    slide.addEventListener('pointercancel', function(){{ dragging = false; }});
    slide.addEventListener('keydown', function(e){{
      var cur = parseFloat(slide.getAttribute('aria-valuenow')) || 50;
      if(e.key === 'ArrowLeft'){{ setPct(cur - 5); e.preventDefault(); }}
      else if(e.key === 'ArrowRight'){{ setPct(cur + 5); e.preventDefault(); }}
    }});
  }});
}})();
</script>
</body></html>"""


@app.api_route("/examples/{slug}", methods=["GET", "HEAD"], response_class=HTMLResponse)
def examples_page(slug: str, request: Request) -> HTMLResponse:
    """SEO showcase page: a category of real before/after pairs (source photo ->
    typography portrait) with real on-page copy and an FAQ, distinct from the
    buyable /gallery catalog above -- nothing here is for sale, it exists to rank
    and to prove quality before a visitor starts their own portrait. Scoped to
    Typortrait.com and PawsInWords.com only (see examples_content.EXAMPLES); any
    other brand host 404s. Renders with whichever image pairs are actually on
    disk under static/examples/<slug>/ -- ships before every photo exists and
    fills in as files are added, no redeploy needed."""
    import html as _h
    import json as _j

    cat = examples_content.EXAMPLES.get(slug)
    if not cat:
        raise HTTPException(status_code=404, detail="not_found")
    host = request.headers.get("host", "") or ""
    # ?brand= override, same convention as the homepage's brand routing (root_page) --
    # staging has one hostname, so this is how a brand-specific page gets tested there.
    brand_q = (request.query_params.get("brand", "") or "").lower()
    site = _site_brand(brand_id=brand_q, host=host)
    if site["fav"] != cat["brand"]:
        raise HTTPException(status_code=404, detail="not_found")

    base = _req_base(request)
    page_url = f"{base}/examples/{slug}"
    ex_dir = STATIC_DIR / "examples" / slug
    pairs = [img for img in cat["images"] if _examples_pair_ready(ex_dir, img["id"])]
    # Cap the DISPLAYED grid to a clean single row on desktop -- a category with more
    # ready images (dog-portraits has 7 on disk) still only shows _EXAMPLES_GRID_CAP,
    # so the last row never dangles with one orphaned card. The rest stay rendered on
    # disk and tracked by render-examples.sh; they're just not shown on this page.
    pairs = pairs[:_EXAMPLES_GRID_CAP]
    list_items, hero_img = [], ""
    for img in pairs:
        iid = img["id"]
        if not hero_img:
            # The compressed card, not the full 1600px render -- this is what social
            # platforms fetch for a link preview, and a multi-MB og:image is slow or
            # gets rejected outright by some crawlers.
            hero_img = f"{base}/static/examples/{slug}/{iid}-after-card.jpg"
        list_items.append({"@type": "ListItem", "position": len(list_items) + 1, "name": img["label"]})

    if cat.get("template") == "rich":
        return HTMLResponse(_rich_examples_html(cat, pairs, site, page_url, hero_img, slug, base, host))

    cards = ""
    for img in pairs:
        iid = _h.escape(img["id"])
        label = _h.escape(img["label"])
        words_disp = " &middot; ".join(
            _h.escape(w.strip()) for w in img.get("words", "").split(",") if w.strip())
        cards += (
            f'<figure class="pair">'
            f'<div class="slide" role="slider" tabindex="0" aria-label="Drag to compare {label}" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">'
            f'<img class="after" src="/static/examples/{slug}/{iid}-after-card.jpg" alt="{label}" loading="lazy" decoding="async">'
            f'<img class="before" src="/static/examples/{slug}/{iid}-before-card.jpg" alt="Original source photo for {label}" loading="lazy" decoding="async" style="clip-path:inset(0 50% 0 0)">'
            f'<div class="handle" style="left:50%"><span class="grip">&#8596;</span></div>'
            f'<span class="tag tag-l">Photo</span><span class="tag tag-r">{_h.escape(site["name"])}</span>'
            f'<a class="viewlg" href="/static/examples/{slug}/{iid}-after.png" target="_blank" rel="noopener" '
            f'aria-label="View full-size image of {label}">&#128269; View large</a>'
            f'</div>'
            f'<figcaption>{label}'
            + (f'<span class="words">Words: {words_disp}</span>' if words_disp else '')
            + '</figcaption>'
            f'</figure>'
        )

    # Cross-link the OTHER categories for this same brand -- never across brands, a
    # PawsInWords visitor should never land on a human-portrait page. Only link to a
    # category that already has a real pair on disk, same bar the sitemap uses, so a
    # visitor never clicks through to an empty "coming soon" page.
    #
    # Carry ?brand= only when THIS host's own Host header wouldn't naturally resolve to
    # it -- i.e. we only got to this page via the override (staging's one hostname).
    # A real brand domain (pawsinwords.com) resolves correctly on its own, so its
    # internal links stay clean without a stray query param.
    _host_only_brand = _site_brand(host=host)["fav"]
    _qs = f"?brand={cat['brand']}" if _host_only_brand != cat["brand"] else ""
    more_links = ""
    for oslug, ocat in examples_content.EXAMPLES.items():
        if oslug == slug or ocat["brand"] != cat["brand"]:
            continue
        oex_dir = STATIC_DIR / "examples" / oslug
        oready = any(_examples_pair_ready(oex_dir, img["id"]) for img in ocat["images"])
        if not oready:
            continue
        more_links += f'<a href="/examples/{_h.escape(oslug)}{_qs}">{_h.escape(ocat.get("nav_label", ocat["h1"]))}</a>'
    more_html = (f'<nav class="more"><b>More examples:</b>{more_links}</nav>'
                if more_links else "")

    faq_html = "".join(
        f'<div class="qa"><h3>{_h.escape(q)}</h3><p>{_h.escape(a)}</p></div>'
        for q, a in cat.get("faq", []))
    faq_ld = [{"@type": "Question", "name": q,
               "acceptedAnswer": {"@type": "Answer", "text": a}}
              for q, a in cat.get("faq", [])]

    ld = _j.dumps({
        "@context": "https://schema.org",
        "@graph": [
            {"@type": "CollectionPage", "name": cat["h1"], "description": cat["meta"],
             "url": page_url, "isPartOf": {"@type": "WebSite", "name": site["name"], "url": base + "/"},
             "mainEntity": {"@type": "ItemList", "numberOfItems": len(pairs), "itemListElement": list_items}},
            {"@type": "FAQPage", "mainEntity": faq_ld},
        ],
    })

    note = ("" if pairs else
            '<p class="soon">More examples for this category are on the way.</p>')

    html = f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{_fav_links(site["fav"])}
<title>{_h.escape(cat['title'])}</title>
<meta name="description" content="{_h.escape(cat['meta'])}">
<link rel="canonical" href="{_h.escape(page_url)}">
<meta property="og:type" content="website">
<meta property="og:title" content="{_h.escape(cat['h1'])}">
<meta property="og:description" content="{_h.escape(cat['meta'])}">
<meta property="og:url" content="{_h.escape(page_url)}">
{f'<meta property="og:image" content="{_h.escape(hero_img)}">' if hero_img else ''}
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{_h.escape(cat['h1'])}">
<meta name="twitter:description" content="{_h.escape(cat['meta'])}">
{f'<meta name="twitter:image" content="{_h.escape(hero_img)}">' if hero_img else ''}
<script type="application/ld+json">{ld}</script>
<style>
  :root{{color-scheme:light dark;--ink:#1c2430;--sub:#5a6472;--bg:#faf8f4;--card:#fff;--line:#e7e2d8;--accent:#1c3a5e}}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
  .wrap{{max-width:920px;margin:0 auto;padding:40px 20px 80px}}
  .eyebrow{{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}}
  h1{{font-size:clamp(28px,4vw,40px);line-height:1.15;margin:8px 0 20px;text-wrap:balance}}
  .intro{{color:var(--sub);font-size:17px;max-width:65ch}}
  .intro p{{margin:0 0 14px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:28px;margin:36px 0}}
  .pair{{margin:0}}
  .slide{{position:relative;aspect-ratio:4/5;overflow:hidden;border-radius:12px;background:#111;
    box-shadow:0 1px 3px rgba(0,0,0,.15);cursor:ew-resize;touch-action:none;-webkit-user-select:none;user-select:none}}
  .slide img{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;
    -webkit-user-drag:none;pointer-events:none}}
  .handle{{position:absolute;top:0;bottom:0;width:2px;background:rgba(255,255,255,.9);
    transform:translateX(-1px);pointer-events:none;z-index:2}}
  .grip{{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:34px;height:34px;
    border-radius:50%;background:#fff;box-shadow:0 2px 8px rgba(0,0,0,.28);display:flex;
    align-items:center;justify-content:center;color:var(--ink);font-size:14px;font-weight:700;line-height:1}}
  .tag{{position:absolute;top:10px;font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;
    color:#fff;background:rgba(0,0,0,.45);padding:3px 8px;border-radius:20px;pointer-events:none}}
  .tag-l{{left:10px}} .tag-r{{right:10px}}
  .viewlg{{position:absolute;left:10px;bottom:10px;font-size:12px;font-weight:600;color:#fff;
    background:rgba(0,0,0,.55);padding:6px 12px;border-radius:20px;text-decoration:none;
    backdrop-filter:blur(2px);z-index:3}}
  .viewlg:hover,.viewlg:focus-visible{{background:rgba(0,0,0,.75)}}
  figcaption{{font-size:13px;color:var(--sub)}}
  figcaption .words{{display:block;margin-top:3px;font-size:11.5px;letter-spacing:.02em;
    color:var(--sub);opacity:.8}}
  .faq{{margin-top:48px;border-top:1px solid var(--line);padding-top:28px}}
  .qa{{margin:0 0 20px}}
  .qa h3{{font-size:16px;margin:0 0 4px}}
  .qa p{{margin:0;color:var(--sub)}}
  .soon{{color:var(--sub);font-style:italic}}
  .cta{{display:inline-block;margin-top:32px;background:var(--accent);color:#fff;text-decoration:none;
    font-weight:600;padding:14px 26px;border-radius:8px}}
  .cta:hover{{opacity:.92}}
  .more{{margin-top:28px;font-size:14px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}}
  .more b{{color:var(--ink);font-weight:600}}
  .more a{{color:var(--accent);text-decoration:none}}
  .more a:hover{{text-decoration:underline}}
  @media (prefers-color-scheme:dark){{
    :root:not([data-theme="light"]){{--ink:#eee;--sub:#a7aeb8;--bg:#14171c;--card:#1c2027;--line:#2a2f38}}
  }}
  :root[data-theme="dark"]{{--ink:#eee;--sub:#a7aeb8;--bg:#14171c;--card:#1c2027;--line:#2a2f38}}
</style>
</head><body>
<div class="wrap">
  <div class="eyebrow">{_h.escape(cat['eyebrow'])}</div>
  <h1>{_h.escape(cat['h1'])}</h1>
  <div class="intro">{cat['intro_html']}</div>
  {note}
  <div class="grid">{cards}</div>
  <a class="cta" href="/">Start your own portrait &rarr;</a>
  {more_html}
  <div class="faq">{faq_html}</div>
</div>
<script>
// Drag-to-compare via Pointer Events + touch-action:none (see the identical, more
// detailed comment on the "rich" template's copy of this script) -- reliable on iOS
// Safari, unlike an <input type="range" opacity:0> overlay which only drags from its
// invisible native thumb.
(function(){{
  document.querySelectorAll('.slide').forEach(function(slide){{
    var before = slide.querySelector('.before');
    var handle = slide.querySelector('.handle');
    if(!before || !handle) return;
    var dragging = false;
    function setPct(p){{
      p = Math.max(2, Math.min(98, p));
      before.style.clipPath = 'inset(0 ' + (100 - p) + '% 0 0)';
      handle.style.left = p + '%';
      slide.setAttribute('aria-valuenow', Math.round(p));
    }}
    function fromX(x){{
      var r = slide.getBoundingClientRect();
      if(r.width) setPct((x - r.left) / r.width * 100);
    }}
    slide.addEventListener('pointerdown', function(e){{
      if(e.target.closest('.viewlg')) return;
      dragging = true;
      try{{ slide.setPointerCapture(e.pointerId); }}catch(_){{}}
      fromX(e.clientX);
      e.preventDefault();
    }});
    slide.addEventListener('pointermove', function(e){{ if(dragging) fromX(e.clientX); }});
    slide.addEventListener('pointerup', function(){{ dragging = false; }});
    slide.addEventListener('pointercancel', function(){{ dragging = false; }});
    slide.addEventListener('keydown', function(e){{
      var cur = parseFloat(slide.getAttribute('aria-valuenow')) || 50;
      if(e.key === 'ArrowLeft'){{ setPct(cur - 5); e.preventDefault(); }}
      else if(e.key === 'ArrowRight'){{ setPct(cur + 5); e.preventDefault(); }}
    }});
  }});
}})();
</script>
</body></html>"""
    return HTMLResponse(html)


@app.get("/products")
def list_products(brand: str = "", gallery: int = 0) -> JSONResponse:
    """Storefront catalog (prices, shipping, sizes) — single source of truth so
    the UI never hardcodes prices. `brand` selects channel pricing (the memorial/
    EverLoved brand carries commission-adjusted prices); `gallery=1` selects the
    Sacred Collection schedule. `fulfillment_configured` tells the front-end whether
    physical print-on-demand is live."""
    return JSONResponse({
        "ok": True,
        "currency": CURRENCY,
        "products": products.public_catalog(
            memorial=products.is_memorial_channel(brand), gallery=bool(gallery)),
        "fulfillment_configured": bool(PRINTFUL_API_TOKEN),
    })


# Per-brand checkout presentation. A ?brand front-end (e.g. lovedinwords) sets the
# attribution source (stored as the recipe "ref"), which here drives the
# checkout/receipt line-item NAME so it matches the brand the customer came from.
# The card STATEMENT DESCRIPTOR is handled account-wide in Stripe (a single neutral
# descriptor that suits every brand), so we do NOT set a per-charge descriptor —
# a per-charge override would fight the account-wide value. Unknown/empty source
# falls back to the Typortrait name.
_CHECKOUT_BRANDS = {
    "lovedinwords": {"name": "Loved in Words", "home": "https://lovedinwords.com"},
    "faithinwords": {"name": "Faith in Words", "home": "https://faithinwords.com"},
    "pawsinwords": {"name": "Paws in Words", "home": "https://pawsinwords.com"},
}


def _checkout_brand(ref: str) -> dict:
    return _CHECKOUT_BRANDS.get((ref or "").strip().lower(), {"name": "Typortrait"})


def _req_base(request: Request) -> str:
    """Host the user is actually on (from the proxy-passed Host header), so a checkout
    redirect never bounces app<->staging. Falls back to PUBLIC_BASE_URL. ONLY for
    user-facing redirects (Stripe success/cancel) -- server-to-server URLs that must be
    publicly reachable (Printful fetch, og:image, receipt emails) keep PUBLIC_BASE_URL."""
    host = request.headers.get("host")
    if not host:
        return PUBLIC_BASE_URL.rstrip("/")
    proto = (request.headers.get("x-forwarded-proto", "") or "https").split(",")[0].strip() or "https"
    return f"{proto}://{host}"


@app.post("/checkout")
def checkout(
    request: Request,
    job: str = Form(...),
    sku: str = Form("digital"),
    size: Optional[str] = Form(None),
    fmt: str = Form("png"),
) -> JSONResponse:
    """Create a Stripe Checkout session for either the digital download or a
    physical print. `sku` selects the product; the default "digital" preserves
    the original (and live) download flow exactly. Physical orders additionally
    collect a shipping address via Stripe and are fulfilled by Printful through
    the /webhook/stripe handler."""
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    product = products.get(sku)
    if not product:
        return JSONResponse({"ok": False, "error": "unknown_product"}, status_code=400)
    # The job's inputs (recipe) are persisted at render time; the high-res PNG is
    # composed from them lazily at download / fulfillment time.
    if not (PRIVATE_DIR / f"{job}.json").exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    ref, recipe_brand = "", ""
    try:  # referral/source tag + active brand skin, both captured at render time
        _rec = json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8"))
        ref = str(_rec.get("ref", ""))[:40]                # partner attribution (also drives memorial pricing)
        recipe_brand = str(_rec.get("brand", ""))[:40]     # active skin (pawsinwords / faithinwords / …)
    except Exception:  # noqa: BLE001
        ref, recipe_brand = "", ""
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    # Charge branding: a direct visitor (e.g. pawsinwords.com) has no `ref`, so fall back to the
    # active brand skin -> the Stripe page + card statement read "Paws in Words", not "Typortrait".
    # `ref` is still what drives pricing/attribution below; only the DISPLAY name uses the fallback.
    brand = _checkout_brand(ref if (ref or "").strip().lower() in _CHECKOUT_BRANDS else recipe_brand)
    _desc = _stmt_desc(brand["name"])
    eff_price, eff_ship = products.price_for(product, products.is_memorial_channel(ref))   # memorial/EverLoved channel = commission-adjusted price

    # --- Digital download: unchanged from the live synchronous-verify flow ----
    if not product.physical:
        try:
            session = _create_checkout(_desc,
                mode="payment",
                line_items=[{
                    "quantity": 1,
                    "price_data": {
                        "currency": CURRENCY,
                        "unit_amount": DOWNLOAD_PRICE_CENTS,
                        "product_data": {"name": f"{brand['name']} — high-resolution download"},
                    },
                }],
                metadata={"job": job, "ref": ref},
                success_url=f"{_req_base(request)}/success?job={job}&session_id={{CHECKOUT_SESSION_ID}}",
                cancel_url=f"{_req_base(request)}/static/index.html?canceled=1",
            )
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "stripe_error", "detail": str(e)}, status_code=502)
        return JSONResponse({"ok": True, "url": session.url})

    # --- Physical print: gated on a configured Printful token + valid size ----
    if not PRINTFUL_API_TOKEN:
        return JSONResponse({"ok": False, "error": "fulfillment_unconfigured"}, status_code=503)
    variant_id = products.resolve_variant_id(product, size)
    if variant_id is None and not product.bundle_items:
        return JSONResponse(
            {"ok": False, "error": "missing_or_invalid_size",
             "sizes": list(product.size_variants.keys()) if product.size_variants else []},
            status_code=400,
        )
    if product.bundle_items:
        variant_id = product.bundle_items[0][0]   # representative variant: keeps the order row + paid-gate happy (fulfillment expands the full bundle)
    order_id = uuid.uuid4().hex[:16]
    ext = "svg" if fmt == "svg" else "png"
    label_size = f" — {size}" if size else ""
    line_items: List[dict] = [{
        "quantity": 1,
        "price_data": {
            "currency": CURRENCY,
            "unit_amount": eff_price,
            "product_data": {"name": f"{brand['name']} — {product.name}{label_size}"},
        },
    }]
    if eff_ship > 0:
        line_items.append({
            "quantity": 1,
            "price_data": {
                "currency": CURRENCY,
                "unit_amount": eff_ship,
                "product_data": {"name": "Shipping (USA)"},
            },
        })
    try:
        session = _create_checkout(_desc,
            mode="payment",
            line_items=line_items,
            metadata={"job": job, "sku": sku, "size": size or "", "order_id": order_id, "fmt": ext, "ref": ref},
            shipping_address_collection={"allowed_countries": ["US"]},
            phone_number_collection={"enabled": True},
            success_url=f"{_req_base(request)}/order/{order_id}?session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{_req_base(request)}/static/index.html?canceled=1",
        )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "stripe_error", "detail": str(e)}, status_code=502)
    try:
        orders_db.create_pending(
            order_id=order_id,
            stripe_session_id=session.id,
            job_id=job,
            sku=sku,
            size=size,
            variant_id=variant_id,
            price_cents=eff_price,
            shipping_cents=eff_ship,
            currency=CURRENCY,
            ref=ref,
        )
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "order_persist_failed", "detail": str(e)},
                            status_code=500)
    return JSONResponse({"ok": True, "url": session.url, "order_id": order_id})


def _stripe_to_dict(obj):
    """Stripe SDK v15+ removed dict-style `.get()` from StripeObject; convert
    to a plain dict by round-tripping through JSON (Stripe objects' __str__
    emits canonical JSON) so the rest of the code can treat them as dicts."""
    if obj is None or isinstance(obj, (str, int, float, bool, list)):
        return obj
    if isinstance(obj, dict):
        return obj
    try:
        return json.loads(str(obj))
    except (ValueError, TypeError):
        return {}


# One composer per output file, and an atomic write.
#
# `path.exists()` goes true the moment the file is CREATED, not when it is complete, and
# write_bytes is not atomic -- so two callers racing on the same job could serve a truncated
# PNG, and both would spend ~30s composing the same image. Rare when only /download composed;
# routine now that the loupe warms the same file on open and may be clicked mid-compose.
_CLEAN_LOCKS: Dict[str, _threading.Lock] = {}
_CLEAN_LOCKS_GUARD = _threading.Lock()


def _clean_lock(key: str) -> _threading.Lock:
    with _CLEAN_LOCKS_GUARD:
        return _CLEAN_LOCKS.setdefault(key, _threading.Lock())


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory, then rename. A reader either sees the
    old file or the complete new one, never a half-written PNG."""
    tmp = path.with_suffix(path.suffix + f".tmp{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass


def _ensure_clean_png(job: str, aspect: Optional[float] = None) -> Optional[Path]:
    """Compose (once) and return the path to the clean print-resolution PNG for
    `job`, or None if the job's inputs are missing or composition fails.

    The expensive layout build is reused from the stored mask; only the photo is
    re-derived and composited at print resolution. Idempotent: returns the
    cached file if it already exists. Shared by the paid /download path and the
    signed /printful-fetch art URL so both produce byte-identical output.

    `aspect` is the print canvas aspect (width/height). It defaults to 4:5 (the
    digital download / on-screen proof, cached as `{job}.png`); a physical order
    passes its product's true aspect (e.g. 0.75 for an 18x24 poster) and the file
    is composed + cached per aspect (`{job}.a750.png`) so the art matches the
    physical size -- face centered, ground-padded, never cropped or stretched."""
    recipe_path = PRIVATE_DIR / f"{job}.json"
    src_path = PRIVATE_DIR / f"{job}.src"
    if not recipe_path.exists() or not src_path.exists():
        return None
    # Digital download / on-screen proof (aspect=None) recomposes at the shape the buyer
    # chose in the studio (stored in the recipe); a physical order passes its product aspect.
    if aspect is None:
        try:
            aspect = float(json.loads(recipe_path.read_text(encoding="utf-8")).get("aspect", _PRINT_ASPECT))
        except Exception:  # noqa: BLE001
            aspect = _PRINT_ASPECT
    tag = "" if abs(aspect - _PRINT_ASPECT) < 0.005 else f".a{int(round(aspect * 1000))}"
    path = PRIVATE_DIR / f"{job}{tag}.png"
    if path.exists():
        return path
    # Serialise on this exact output. The second caller waits, then finds the finished file
    # on the re-check below instead of composing it a second time.
    with _clean_lock(str(path)):
        if path.exists():
            return path
        return _compose_clean_png(job, aspect, path, recipe_path, src_path)


def _compose_clean_png(job, aspect, path, recipe_path, src_path):
    """The composition itself. Split out only so the lock above reads as one statement."""
    try:
        from .pipeline.tonal import compose_layered, render_layered_png, custom_poster
        r = json.loads(recipe_path.read_text(encoding="utf-8"))
        # Rebuild the user-picked color for a "custom" ink so the paid file matches
        # the preview.
        dl_custom = custom_poster(r.get("ink_hex")) if (r.get("ink") == "custom" and r.get("ink_hex")) else None
        dl_sun = bool(r.get("sunglasses"))     # manual opaque-lens flag -> match the preview
        _dlsf = r.get("sunglass_faces")        # per-subject lens selection -> match the preview
        dl_sunf = list(_dlsf) if isinstance(_dlsf, (list, tuple)) else None
        if r.get("woven"):
            # Woven (staging experiment): the paid file the way the preview was made, the pet
            # engine with the person as its subject, at download resolution.
            from .pet_v2.engine import render_pet_portrait_v2
            from .pipeline.displacement import BACKDROPS as _BD
            _dl_rgb = None
            if r.get("backdrop") in _BD:
                _b, _g, _r = _BD[r.get("backdrop")]
                _dl_rgb = (float(_r), float(_g), float(_b))
            _dl_fin, _dl_fin_rgb = _woven_finish(r.get("backdrop"))   # florals and the Cutout, as the preview had them
            if _dl_fin_rgb is not None:
                _dl_rgb = _dl_fin_rgb
            png_bytes = render_pet_portrait_v2(
                _woven_tone(src_path.read_bytes(), r.get("ink"), r.get("ink_hex")),   # the type colour, as the preview had it
                (r.get("text", "") or ""),
                ground={"paper": "paper", "navy": "dark", "black": "charcoal"}.get(r.get("ground") or "navy", "dark"),
                ground_override=_dl_rgb, finish=_dl_fin,
                height=int(round(DOWNLOAD_PNG_WIDTH / max(0.5, aspect))),
                print_aspect=aspect, type_scale=0.30, subject="human")
            if not png_bytes:
                return None
            _write_atomic(path, png_bytes)
            return path
        if r.get("pet"):
            # Paws in Words: paid file via the pet engine, on a 4:5 gallery print canvas at
            # download resolution. Skips the face pipeline entirely.
            from .pet_proto import render_pet_portrait_dispatch as render_pet_portrait
            # pet_type_scale is the authoritative, exact value the preview actually rendered
            # at (added alongside the continuous slider). Only an OLDER recipe, saved before
            # the slider existed, lacks that field -- those still carry the legacy label
            # (small/medium/large) under pet_type, resolved the same way _resolve_pet_type_scale
            # always has. A recipe with neither (should not happen) falls back to "small",
            # matching the previous behavior for that same edge case.
            _dl_pt = r.get("pet_type_scale")
            if _dl_pt is None:
                _dl_pt = _resolve_pet_type_scale(r.get("pet_type"))
            png_bytes = render_pet_portrait(
                src_path.read_bytes(), (r.get("text", "") or ""),
                ground=(r.get("pet_ground") or "dark"),
                height=int(round(DOWNLOAD_PNG_WIDTH / max(0.5, aspect))),
                print_aspect=aspect, type_scale=_dl_pt)
            if not png_bytes:
                return None
            _write_atomic(path, png_bytes)
            return path
        warns2 = WarningCollector()
        _bgmask = None
        _bgm_path = PRIVATE_DIR / f"{job}.bgmask.png"
        if _bgm_path.exists():
            try:
                import cv2
                import numpy as _np
                _bgmask = cv2.imdecode(_np.frombuffer(_bgm_path.read_bytes(), _np.uint8), cv2.IMREAD_GRAYSCALE)
            except Exception:  # noqa: BLE001
                _bgmask = None
        an = analyze_image(src_path.read_bytes(), RenderConfig(), warns2, manual_mask=_bgmask)
        if r.get("style") == "displacement" or r.get("disp_route"):
            # r.get("disp_route"): a Mosaic/Passage render routed through the Lifelike
            # engine (photographic mode) -- the paid file recomposes through displacement
            # too, using the same words/message + flow the preview used.
            from .pipeline.displacement import render_displacement_portrait
            png_bytes = render_displacement_portrait(
                an, (r.get("text", "") or "").split(),
                ground=r.get("ground", "navy"), out_width=DOWNLOAD_PNG_WIDTH,
                uppercase=bool(r.get("uppercase", True)), flow=bool(r.get("flow")),
                ink=r.get("ink"), ink_hex=r.get("ink_hex"),   # custom color sculpts as its own light tint
                print_aspect=aspect, backdrop=r.get("backdrop"),
                # Same passes as the preview render -- the paid file must match what the
                # buyer approved on screen (breathe kill-switch + per-style variety: a
                # routed Mosaic flattens to a varied word-cloud, like the preview).
                breathe=STUDIO_BREATHE,
                variety=(1.0 if (r.get("disp_route") and r.get("style") == "words") else WORD_VARIETY),
                # Same word size the preview used. The recipe stores min_font_px, so this
                # reads the buyer's own choice rather than a default.
                word_scale=float(r.get("word_scale") or 1.0),
                sunglasses=dl_sun, sunglass_faces=dl_sunf)
            if not png_bytes:
                return None
            _write_atomic(path, png_bytes)
            return path
        mask_path = PRIVATE_DIR / f"{job}.mask.svg"
        if mask_path.exists():
            from .pipeline.tonal import _MSG_BOOST
            dl_boost = _MSG_BOOST if r.get("style") == "message" else 0.0
            png_bytes = compose_layered(
                mask_path.read_text(encoding="utf-8"), an,
                r.get("ink", "navy"), bool(r.get("remove_bg", True)), DOWNLOAD_PNG_WIDTH,
                light=bool(r.get("light", False)), boost=dl_boost, print_aspect=aspect,
                custom=dl_custom, sunglasses=dl_sun, backdrop=r.get("backdrop"))
        else:  # no stored mask (e.g. light/engraving renders) or older jobs:
            # recompose at print size. Reuse the chosen word size so the paid
            # download matches the preview (light mode has no baked mask).
            cfg2 = RenderConfig()
            try:
                if r.get("min_font_px"):
                    cfg2.min_font_px = float(r["min_font_px"])
            except (TypeError, ValueError):
                pass
            png_bytes, _, _, _ = render_layered_png(
                an, r["text"], r.get("style", "words"), cfg2, warns2,
                ink=r.get("ink", "navy"), remove_bg=bool(r.get("remove_bg", True)),
                light=bool(r.get("light", False)), out_width=DOWNLOAD_PNG_WIDTH, render_w=2600,
                uppercase=bool(r.get("uppercase", True)), print_aspect=aspect, custom=dl_custom,
                sunglasses=dl_sun, backdrop=r.get("backdrop"))
        if not png_bytes:
            return None
        _write_atomic(path, png_bytes)
        return path
    except Exception:  # noqa: BLE001
        return None


def _bundle_label(job: str) -> str:
    """Brand name stamped on the digital-bundle files (download filename + readme),
    from the job's recipe brand. Each sub-brand gets its own label; the generic
    studio stays 'Typortrait'."""
    try:
        b = str(json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8")).get("brand") or "")
    except Exception:  # noqa: BLE001
        b = ""
    return {
        "lovedinwords": "LovedInWords", "keepsake": "LovedInWords", "everloved": "LovedInWords",
        "faithinwords": "FaithInWords", "pawsinwords": "PawsInWords",
    }.get(b, "Typortrait")


def _bundle_readme(label: str) -> str:
    site = {"LovedInWords": "LovedInWords.com", "FaithInWords": "FaithInWords.com",
            "PawsInWords": "PawsInWords.com"}.get(label, "Typortrait.com")
    signoff = (f"With gratitude,\n{site}  ·  powered by Typortrait\n"
               if label in ("LovedInWords", "FaithInWords", "PawsInWords") else f"Thank you,\n{site}\n")
    return (
        f"Your {label} Keepsake — Digital Files\n"
        "==========================================\n\n"
        "Thank you. Inside this folder is your portrait, ready for every screen and for print:\n\n"
        "  • Print (high-resolution).png  — full quality, no watermark. Print it at home or\n"
        "    at any photo lab, up to poster size.\n"
        "  • Phone Wallpaper.png          — sized for your phone's lock screen.\n"
        "  • Desktop Wallpaper.png        — sized for a computer background.\n"
        "  • Square (for sharing).png     — perfect for sharing.\n\n"
        "To set the phone wallpaper: save the Phone image to your photos, then open\n"
        "Settings → Wallpaper (iPhone), or long-press the home screen → Wallpapers (Android).\n\n"
        + signoff
    )


# ---- The print file as a background job ---------------------------------------------------
# A paying DIGITAL customer used to wait on one browser-blocking GET while the print master
# was composed (30-45 s for the human engine; 64 s at 2400px for the v2 pet engine, more on
# a slow box or with a second buyer), with nginx cutting the request at 120 s. The physical
# path never had this problem: the webhook hands the compose to a thread. Digital now does
# the same. The webhook (and /success, in case the webhook lags or was missed) starts the
# warm; the success page polls /download/status and only fetches once the file exists.
_WARMING: set = set()
_WARMING_GUARD = _threading.Lock()


def _digital_files_ready(job: str) -> bool:
    return (PRIVATE_DIR / f"{job}.bundle.zip").exists()


def _warm_digital_files(job: str) -> None:
    """Compose the print master and the wallpaper bundle for `job` on a daemon thread, once.
    Idempotent: a job already warming, or already on disk, is left alone. Never raises --
    a failure here just means /download composes inline as it always did."""
    if _digital_files_ready(job):
        return
    with _WARMING_GUARD:
        if job in _WARMING:
            return
        _WARMING.add(job)

    def _run():
        try:
            _ensure_wallpaper_bundle(job)
        except Exception as e:  # noqa: BLE001
            print(f"[warm] {job}: {e!r}", flush=True)
        finally:
            with _WARMING_GUARD:
                _WARMING.discard(job)

    _threading.Thread(target=_run, name=f"warm-{job}", daemon=True).start()


@app.get("/download/status")
def download_status(job: str):
    """Is the paid file for `job` composed yet? Polled by the success page every few seconds
    so the browser never sits on a long request. Reveals only a boolean about a random job
    id; the file itself still needs the paid session on /download."""
    job = re.sub(r"[^A-Za-z0-9_-]", "", job or "")[:40]
    if not job or not (PRIVATE_DIR / f"{job}.json").exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    with _WARMING_GUARD:
        warming = job in _WARMING
    return JSONResponse({"ok": True, "ready": _digital_files_ready(job), "warming": warming})


def _ensure_wallpaper_bundle(job: str) -> Optional[Path]:
    """Build (once) the 'digital everywhere' ZIP for a job: the print master plus
    phone / desktop / square wallpapers and a short read-me. Cached on disk next to
    the other job artifacts, brand-labeled from the recipe. Returns None if the
    clean master can't be produced or the bundle can't be built (callers fall back
    to the single print PNG so a purchase is never broken by this value-add)."""
    zip_path = PRIVATE_DIR / f"{job}.bundle.zip"
    if zip_path.exists():
        return zip_path
    master = _ensure_clean_png(job)
    if master is None:
        return None
    try:
        import zipfile
        from .wallpaper import build_wallpaper_set
        label = _bundle_label(job)
        master_bytes = master.read_bytes()
        wp = build_wallpaper_set(master_bytes)
        tmp = zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{label} - Print (high-resolution).png", master_bytes)
            z.writestr(f"{label} - Phone Wallpaper.png", wp["phone"])
            z.writestr(f"{label} - Desktop Wallpaper.png", wp["desktop"])
            z.writestr(f"{label} - Square (for sharing).png", wp["square"])
            z.writestr("Read Me.txt", _bundle_readme(label))
        tmp.replace(zip_path)
        return zip_path
    except Exception:  # noqa: BLE001 — never break fulfillment; caller falls back to PNG
        return None


def _ensure_gallery_bundle(item: str, label: str = "Typortrait") -> Optional[Path]:
    """The 'digital everywhere' ZIP for a fixed gallery item: the high-res master +
    phone/desktop/square wallpapers + read-me, built from the item's master. Cached on
    disk, keyed by (item, label) so a brand's cached zip never leaks another brand's
    wordmark into the internal filenames/read-me. Returns None if the master is missing
    or the bundle can't be built (caller then serves the single master PNG so a purchase
    is never broken by this value-add)."""
    safe_label = re.sub(r"[^A-Za-z0-9]+", "", label) or "Typortrait"
    zip_path = PRIVATE_DIR / f"gallery-{item}.{safe_label}.bundle.zip"
    if zip_path.exists():
        return zip_path
    mp = gallery_catalog.master_path(item)
    if mp is None:
        return None
    try:
        import zipfile
        from .wallpaper import build_wallpaper_set
        master_bytes = Path(mp).read_bytes()
        wp = build_wallpaper_set(master_bytes)
        tmp = zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{label} - Print (high-resolution).png", master_bytes)
            z.writestr(f"{label} - Phone Wallpaper.png", wp["phone"])
            z.writestr(f"{label} - Desktop Wallpaper.png", wp["desktop"])
            z.writestr(f"{label} - Square (for sharing).png", wp["square"])
            z.writestr("Read Me.txt", _bundle_readme(label))
        tmp.replace(zip_path)
        return zip_path
    except Exception:  # noqa: BLE001
        return None


@app.get("/download")
def download(job: str, session_id: str, fmt: str = "png"):
    """Serve the clean file only after verifying the Stripe payment for `job`."""
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    try:
        sess = stripe.checkout.Session.retrieve(session_id)
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "bad_session"}, status_code=400)
    # Stripe's Session object routes attribute access through __getattr__ and has
    # no dict .get(), so read fields via getattr (with safe defaults).
    paid = getattr(sess, "payment_status", None) == "paid"
    meta = getattr(sess, "metadata", None)
    meta_job = getattr(meta, "job", None) if meta is not None else None
    if not paid or meta_job != job:
        return JSONResponse({"ok": False, "error": "not_paid"}, status_code=402)
    recipe_path = PRIVATE_DIR / f"{job}.json"
    src_path = PRIVATE_DIR / f"{job}.src"
    if not recipe_path.exists() or not src_path.exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    # Compose the print-resolution layered PNG once (idempotent, cached on disk).
    path = _ensure_clean_png(job)
    if path is None:
        return JSONResponse({"ok": False, "error": "export_failed"}, status_code=500)
    # Drop a .paid marker so admin stats can count paid orders accurately
    # without re-querying Stripe per job. Idempotent.
    paid_marker = PRIVATE_DIR / f"{job}.paid"
    if not paid_marker.exists():
        try:
            import time as _time
            paid_marker.write_text(str(int(_time.time())), encoding="utf-8")
        except OSError:
            pass
    # fmt=zip -> the full "digital everywhere" bundle (portrait + phone/desktop/square
    # wallpapers + read-me). Same free value-add redeemers get; fmt=png stays the
    # single print file. Falls back to the PNG if the bundle can't be built.
    if fmt == "zip":
        bundle = _ensure_wallpaper_bundle(job)
        if bundle is not None:
            return FileResponse(str(bundle), media_type="application/zip",
                                filename=f"{_bundle_label(job)}-Keepsake.zip")
    return FileResponse(str(path), media_type="image/png", filename=f"typortrait-{job}.png")


@app.get("/download/card")
def download_card(job: str, session_id: str, name: str = "", dates: str = "",
                  verse: str = "words", layout: str = "classic", custom_verse: str = ""):
    """Bonus print-ready memorial-card PDF (front/back), free with the digital
    download. Gated by the same Stripe verification as /download; the portrait's
    own words (from the recipe) fill the card back."""
    if not STRIPE_SECRET_KEY:
        return JSONResponse({"ok": False, "error": "payments_unconfigured"}, status_code=503)
    if not _session_paid(session_id, job):
        return JSONResponse({"ok": False, "error": "not_paid"}, status_code=402)
    recipe_path = PRIVATE_DIR / f"{job}.json"
    if not recipe_path.exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    clean = _ensure_clean_png(job)
    if clean is None:
        return JSONResponse({"ok": False, "error": "export_failed"}, status_code=500)
    try:
        words_raw = str(json.loads(recipe_path.read_text(encoding="utf-8")).get("text") or "")
    except Exception:  # noqa: BLE001
        words_raw = ""
    seen, words_list = set(), []
    for w in re.split(r"[\s,]+", words_raw):
        w = w.strip()
        if not w or w.lower() in seen:
            continue
        seen.add(w.lower()); words_list.append(w.title())
        if len(words_list) >= 6:
            break
    words = "  -  ".join(words_list) if words_list else "Beloved  -  Always"
    name = (name or "").strip()[:60] or "Beloved"
    dates = (dates or "").strip()[:40]
    layout = layout if layout in ("classic", "bleed", "elegant") else "classic"
    if verse == "custom":
        verse_arg = (custom_verse or "").strip()[:240]          # their own words (literal)
    elif verse in ("words", "psalm23", "light", "none"):
        verse_arg = verse                                       # a preset key
    else:
        verse_arg = "words"
    out_pdf = OUTPUTS_DIR / f"{job}_card.pdf"
    try:
        import memorial_card
        memorial_card.make_card(str(clean), name, dates, words, verse=verse_arg,
                                layout=layout, out_pdf=str(out_pdf))
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "card_failed"}, status_code=500)
    return FileResponse(str(out_pdf), media_type="application/pdf",
                        filename=f"memorial-card-{job}.pdf")


@app.get("/download/card-preview")
def card_preview(job: str, session_id: str, layout: str = "classic"):
    """Tiny live preview of the card FRONT in `layout`, built from the buyer's own
    portrait -- the layout-picker thumbnails on /success. Cached on disk; the page
    falls back to a stock thumbnail client-side if this can't be built."""
    layout = layout if layout in ("classic", "bleed", "elegant") else "classic"
    cache = OUTPUTS_DIR / f"{job}_cardprev_{layout}.png"
    if cache.exists():
        return FileResponse(str(cache), media_type="image/png")
    if not STRIPE_SECRET_KEY or not _session_paid(session_id, job):
        return JSONResponse({"ok": False, "error": "not_paid"}, status_code=402)
    if not (PRIVATE_DIR / f"{job}.json").exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    clean = _ensure_clean_png(job)
    if clean is None:
        return JSONResponse({"ok": False, "error": "export_failed"}, status_code=500)
    try:
        import memorial_card as mc
        import pypdfium2 as pdfium
        tmp = OUTPUTS_DIR / f"{job}_cardprev_{layout}.pdf"
        mc.make_card(str(clean), "", "", "Beloved", verse="none", layout=layout, out_pdf=str(tmp))
        # Rasterize the card front with PDFium (pypdfium2 -- permissive BSD-3-Clause/
        # Apache, self-contained wheel), replacing PyMuPDF/AGPL. PDF y is bottom-up, so
        # the trim-box crop flips through PAGE_H; then thumbnail for the layout picker.
        pdf = pdfium.PdfDocument(str(tmp))
        s = 150 / 72.0
        im = pdf[0].render(scale=s).to_pil().convert("RGB").crop(
            (int(mc.TX0 * s), int((mc.PAGE_H - mc.TY1) * s),
             int(mc.TX1 * s), int((mc.PAGE_H - mc.TY0) * s)))
        im.thumbnail((300, 300))
        im.save(str(cache))
        pdf.close()
        try:
            tmp.unlink()
        except OSError:
            pass
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "preview_failed"}, status_code=500)
    return FileResponse(str(cache), media_type="image/png")


@app.api_route("/printful-fetch/{job}", methods=["GET", "HEAD"])
def printful_fetch(job: str, exp: int, sig: str, a: float = _PRINT_ASPECT):
    """One-time signed URL Printful fetches the clean PNG from.

    The clean file lives in PRIVATE_DIR (paywalled, not statically mounted). For
    physical orders Printful must download the art; we expose it through this
    HMAC-signed, time-limited URL. The art is composed lazily here if it does not
    already exist (our model only stores the recipe + mask, not the big PNG).

    HEAD is supported (same validation) because Printful's fetcher sends a HEAD
    pre-flight to check the file before the GET; a 405 there can make stricter
    fetchers abandon the download. Starlette's FileResponse answers HEAD with the
    correct headers (Content-Type/Content-Length) and an empty body, and the
    lazy compose warms the file so the follow-up GET is served from cache."""
    if not printful.verify_signed_url(job, exp, sig):
        raise HTTPException(status_code=403, detail="invalid_or_expired_signature")
    # `a` is the print aspect (set by the order's product); clamp to a sane band so
    # a malformed value can't drive a runaway canvas. Unsigned -- it only changes
    # padding of the same already-paywalled art, so it carries no extra authority.
    aspect = min(2.0, max(0.4, float(a)))
    path = _ensure_clean_png(job, aspect)
    if path is None:
        raise HTTPException(status_code=404, detail="unknown_job")
    return FileResponse(str(path), media_type="image/png")


def _recipient_from_session(sess: dict) -> Optional[dict]:
    """Map a Stripe Checkout Session's shipping address to Printful's recipient
    schema. Stripe relocated the collected shipping address across API versions:
    2025+ nests it under ``collected_information.shipping_details`` while older
    versions exposed top-level ``shipping_details`` / ``shipping``. Try the new
    path first, then the legacy ones, then fall back to the billing address in
    ``customer_details``. Returns None when no usable street address was
    collected (e.g. digital orders)."""
    collected = sess.get("collected_information") or {}
    ship = (
        (collected.get("shipping_details") if isinstance(collected, dict) else None)
        or sess.get("shipping_details")
        or sess.get("shipping")
        or {}
    )
    if not isinstance(ship, dict):
        ship = {}
    customer = sess.get("customer_details") or {}
    addr = ship.get("address") or {}
    if not addr.get("line1"):
        # Last resort: the billing address Stripe collected on the customer.
        addr = (customer.get("address") or {}) if isinstance(customer, dict) else {}
    if not addr.get("line1"):
        return None
    return {
        "name": ship.get("name") or customer.get("name") or "",
        "address1": addr.get("line1") or "",
        "address2": addr.get("line2") or "",
        "city": addr.get("city") or "",
        "state_code": addr.get("state") or "",
        "country_code": addr.get("country") or "US",
        "zip": addr.get("postal_code") or "",
        "email": customer.get("email") or "",
        "phone": customer.get("phone") or "",
    }


def _fulfill_with_printful(order_id: str, recipient: dict) -> None:
    """Submit a paid physical order to Printful. Idempotent: noop unless the row
    is in 'paid' state with a variant. Caller has just transitioned it to paid."""
    o = orders_db.get(order_id)
    if not o:
        return
    if o["status"] != "paid" or not o["variant_id"]:
        return
    try:
        prod = products.get(str(o["sku"]))
        aspect = prod.print_aspect if prod else _PRINT_ASPECT
        # Compose the high-res print file FIRST so Printful's fetch hits a READY file.
        # (Was a background warm that RACED the order POST: Printful fetches the file
        # during order creation, and for a multi-item bundle the still-composing file
        # pushed the POST past its read timeout. Fulfillment runs off the webhook now,
        # so blocking ~30-45s here is fine.)
        job_id = o["job_id"]
        if str(job_id).startswith("gallery:"):
            # Gallery order: fixed art, no compose. Warm the aspect-padded master and
            # sign a URL to the gallery fetch route instead of the personalized one.
            item = str(job_id).split(":", 1)[1]
            _gallery_print_file(item, aspect)
            signed = printful.signed_print_url(item, aspect=aspect, path="/gallery/printful-fetch")
        else:
            _ensure_clean_png(job_id, aspect)
            signed = printful.signed_print_url(job_id, aspect=aspect)
        placement = "front" if str(o["sku"]).startswith("tshirt") else "default"
        common = dict(recipient=recipient, print_file_url=signed, external_id=order_id,
                      retail_price_cents=o["price_cents"], confirm=PRINTFUL_CONFIRM,
                      placement=placement)
        import time as _time
        res = None
        _last = None
        for _attempt in range(3):
            try:
                if prod and prod.bundle_items:
                    res = printful.create_order(bundle=prod.bundle_items, **common)   # multi-item order
                else:
                    res = printful.create_order(variant_id=o["variant_id"], **common)
                break
            except Exception as _ce:  # noqa: BLE001
                _last = _ce
                # The create may have SUCCEEDED with only the response lost -- that is
                # what a read timeout looks like. Never retry blind: ask Printful whether
                # this external_id already exists. Only a definite 404 justifies another
                # create; an ambiguous lookup raises and lands in mark_error + alert.
                _found = printful.get_order_by_external(order_id)
                if _found:
                    res = _found
                    break
                if _attempt == 2:
                    raise
                _time.sleep(2.0 * (_attempt + 1))
        if res is None:
            raise _last or RuntimeError("printful_create_failed")
        pf_id = res.get("id") if isinstance(res, dict) else None
        orders_db.mark_fulfilling(order_id=order_id, printful_order_id=int(pf_id or 0), raw=res)
    except Exception as e:  # noqa: BLE001
        orders_db.mark_error(order_id=order_id, error_message=str(e))
        try:
            from .admin import send_email, ADMIN_EMAIL
            if ADMIN_EMAIL:
                _d = str(e)[:500]
                send_email(ADMIN_EMAIL,
                           "Order needs attention: Printful submission failed",
                           "<p>Order <b>%s</b> was paid but did not reach Printful.</p><pre>%s</pre>"
                           "<p>Nothing will be produced until this is handled by hand.</p>" % (order_id, _d),
                           "Order %s was paid but did not reach Printful: %s" % (order_id, _d))
        except Exception:
            pass


# ============================= Redemption codes =============================
# A redemption code is a prepaid ticket for ONE product: the recipient enters it
# at /redeem, personalizes the portrait in the normal studio, and the EXISTING
# fulfillment path (digital download or _fulfill_with_printful) runs with NO Stripe
# charge — the sale already happened off-platform (an EverLoved order, a gift, a
# pre-need arrangement). ADDITIVE + FLAG-GATED (TYPO_REDEEM_ENABLED): every route
# here 404s in prod until deliberately enabled, so the live studio/checkout is
# untouched. See app/redemption.py + tools/gen_codes.py.

_REDEEM_COOKIE = "liw_redeem"
_REDEEM_TTL = 2 * 3600            # a redemption session lasts 2h (create + claim)
_REDEEM_DL_TTL = 30 * 60          # signed digital-download link validity


def _redeem_config_error() -> Optional[JSONResponse]:
    """None if redemption can run; a 503 JSON if TYPO_SECRET_KEY is missing (we
    sign the redemption cookie + download links with it)."""
    if not admin_mod.SECRET_KEY:
        return JSONResponse({"ok": False, "error": "redeem_unconfigured"}, status_code=503)
    return None


def _redeem_cookie_make(code: str, sku: str) -> str:
    exp = int(time.time()) + _REDEEM_TTL
    payload = f"{code}|{sku}|{exp}"
    raw = f"{payload}|{admin_mod._sign(payload)}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _redeem_cookie_read(cookie: Optional[str]):
    """Return (canonical_code, sku) from a valid, unexpired cookie, else None."""
    if not cookie or not admin_mod.SECRET_KEY:
        return None
    try:
        padded = cookie + "=" * (-len(cookie) % 4)
        raw = base64.urlsafe_b64decode(padded).decode("utf-8")
        code, sku, exp_s, sig = raw.split("|")
        if int(exp_s) < int(time.time()):
            return None
        if not hmac.compare_digest(admin_mod._sign(f"{code}|{sku}|{exp_s}"), sig):
            return None
        return code, sku
    except Exception:  # noqa: BLE001
        return None


def _redeem_dl_link(code: str, job: str) -> str:
    exp = int(time.time()) + _REDEEM_DL_TTL
    sig = admin_mod._sign(f"redeem-dl|{code}|{job}|{exp}")
    return f"/redeem/download?job={job}&code={code}&exp={exp}&sig={sig}"


def _redeem_dl_ok(code: str, job: str, exp: str, sig: str) -> bool:
    try:
        if int(exp) < int(time.time()):
            return False
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(admin_mod._sign(f"redeem-dl|{code}|{job}|{int(exp)}"), sig or "")


def _redeem_page(code_prefill: str = "", error: str = "") -> HTMLResponse:
    """Standalone, self-contained code-entry page (no studio SPA). Brand-neutral,
    calm, mobile-first — the first thing a grieving recipient sees."""
    err_html = (f'<p class="err">{re.sub(r"[<>]", "", error)}</p>') if error else ""
    prefill = re.sub(r'[^A-Za-z0-9\- ]', "", code_prefill or "")[:40]
    heart_svg = ('<svg class="mark" width="46" height="46" viewBox="0 0 64 64" aria-hidden="true">'
                 '<path d="M32 52 C 14 38, 10 28, 10 20.5 C 10 14.5, 14.8 10, 20.6 10 '
                 'C 25.6 10, 29.9 13.2, 32 17 C 34.1 13.2, 38.4 10, 43.4 10 '
                 'C 49.2 10, 54 14.5, 54 20.5 C 54 28, 50 38, 32 52 Z" fill="#c85b57"/></svg>')
    body = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Redeem your keepsake · Loved in Words</title>
<link rel="icon" type="image/svg+xml" href="/static/favicons/keepsake/favicon.svg">
<link rel="icon" type="image/png" sizes="32x32" href="/static/favicons/keepsake/favicon-32.png">
<link rel="icon" type="image/png" sizes="16x16" href="/static/favicons/keepsake/favicon-16.png">
<link rel="apple-touch-icon" href="/static/favicons/keepsake/apple-touch-icon.png">
<link rel="icon" href="/static/favicons/keepsake/favicon.ico" sizes="any">
<style>
*{{box-sizing:border-box}}
body{{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
 font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
 background:#f4efe8;color:#2b2f36;padding:24px}}
.wrap{{max-width:440px;width:100%}}
.brand{{text-align:center;margin:0 0 18px}}
.brand .mark{{display:block;margin:0 auto 6px}}
.brand .wordmark{{font-family:Georgia,'Times New Roman',serif;color:#42525f;font-size:20px;
 letter-spacing:.01em}}
.card{{background:#fff;width:100%;border-radius:18px;padding:34px 30px;
 box-shadow:0 18px 50px rgba(40,40,60,.10);text-align:center}}
h1{{font-family:Georgia,'Times New Roman',serif;color:#42525f;font-size:24px;margin:0 0 6px}}
.sub{{color:#7a756e;font-size:14.5px;line-height:1.55;margin:0 0 22px}}
input{{width:100%;padding:14px 16px;font-size:18px;letter-spacing:.06em;text-align:center;
 border:1.5px solid #ddd6cc;border-radius:12px;text-transform:uppercase;font-family:inherit}}
input:focus{{outline:none;border-color:#c85b57}}
button{{width:100%;margin-top:14px;padding:14px;font-size:16px;font-weight:700;color:#fff;
 background:#c85b57;border:none;border-radius:999px;cursor:pointer;font-family:inherit}}
button:hover{{background:#b64f4b}}
.err{{background:#fdecea;color:#a12622;border-radius:10px;padding:10px 12px;font-size:14px;margin:0 0 16px}}
.note{{color:#9a948c;font-size:12.5px;margin-top:18px;line-height:1.5}}
.powered{{text-align:center;color:#a49e95;font-size:12px;margin:16px 0 0}}
.powered a{{color:#7a756e;text-decoration:none}}
.powered a:hover{{text-decoration:underline}}
</style></head><body>
<main class="wrap">
  <div class="brand">{heart_svg}<div class="wordmark">Loved in Words</div></div>
  <form class="card" method="post" action="/redeem">
    <h1>Redeem your keepsake</h1>
    <p class="sub">Enter the code from your order to create your personalized word&nbsp;portrait.
     It&rsquo;s already paid for &mdash; this is where you make it yours.</p>
    {err_html}
    <input name="code" value="{prefill}" placeholder="LIW-XXXX-XXXX-XXXX" autocomplete="off"
     autocapitalize="characters" spellcheck="false" autofocus>
    <button type="submit">Continue</button>
    <p class="note">Your code works once and unlocks one keepsake. Keep it private &mdash;
     anyone with the code can redeem it.</p>
  </form>
  {_ba_slider_html(caption="The keepsake you&rsquo;re about to make &mdash; drag to see the transformation.")}
  <p class="powered">Powered by <a href="https://typortrait.com" target="_blank" rel="noopener">Typortrait.com</a></p>
</main></body></html>"""
    return HTMLResponse(body)


@app.get("/redeem", response_class=HTMLResponse)
def redeem_page(code: str = "", err: str = ""):
    """Code-entry page. `?code=` pre-fills it (the link a partner emails); `?err=`
    surfaces a friendly message after a failed attempt."""
    if not REDEEM_ENABLED:
        raise HTTPException(status_code=404)
    messages = {
        "invalid": "That code isn’t valid. Please check it and try again.",
        "used": "This code has already been redeemed.",
        "config": "Redemption isn’t available right now. Please contact support.",
    }
    return _redeem_page(code_prefill=code, error=messages.get(err, ""))


@app.post("/redeem")
def redeem_submit(code: str = Form(...)):
    """Validate a code and, on success, drop a signed 2h cookie and send the
    recipient into the studio in redemption mode."""
    if not REDEEM_ENABLED:
        raise HTTPException(status_code=404)
    if not admin_mod.SECRET_KEY:
        return RedirectResponse(url="/redeem?err=config", status_code=303)
    rec = redeem_db.get(code)
    if not rec:
        return RedirectResponse(url="/redeem?err=invalid", status_code=303)
    if not redeem_db.is_redeemable(code):
        return RedirectResponse(url="/redeem?err=used", status_code=303)
    canonical = rec["code"]
    sku = rec["sku"]
    resp = RedirectResponse(url=f"/static/index.html?redeem=1&brand={REDEEM_BRAND}", status_code=303)
    resp.set_cookie(_REDEEM_COOKIE, _redeem_cookie_make(canonical, sku),
                    httponly=True, secure=PUBLIC_BASE_URL.lower().startswith("https://"),
                    samesite="lax", max_age=_REDEEM_TTL, path="/")
    return resp


@app.get("/redeem/status")
def redeem_status(request: Request):
    """The studio hook calls this on load: reports whether a valid redemption
    cookie is present and, if so, which product it entitles (so the studio can
    lock the picker + show the banner). Inert/negative when the flag is off."""
    if not REDEEM_ENABLED:
        return JSONResponse({"active": False})
    parsed = _redeem_cookie_read(request.cookies.get(_REDEEM_COOKIE))
    if not parsed:
        return JSONResponse({"active": False})
    code, sku = parsed
    product = products.get(sku)
    if not product:
        return JSONResponse({"active": False})
    return JSONResponse({
        "active": True,
        "sku": sku,
        "kind": "physical" if product.physical else "digital",
        "product_name": product.name,
        "needs_size": bool(product.size_variants),
        "sizes": list(product.size_variants.keys()) if product.size_variants else [],
    })


@app.post("/redeem/fulfill")
def redeem_fulfill(
    request: Request,
    job: str = Form(...),
    size: Optional[str] = Form(None),
    name: Optional[str] = Form(None),
    email: Optional[str] = Form(None),
    address1: Optional[str] = Form(None),
    address2: Optional[str] = Form(None),
    city: Optional[str] = Form(None),
    state: Optional[str] = Form(None),
    zip_code: Optional[str] = Form(None, alias="zip"),
    phone: Optional[str] = Form(None),
):
    """Consume the code and run fulfillment with NO Stripe charge. Digital → sign a
    download link. Physical → create a $0 paid order and hand it to the same
    Printful path the webhook uses. Atomic: begin_redeem is the double-spend guard;
    any failure releases the code so the customer can retry."""
    if not REDEEM_ENABLED:
        raise HTTPException(status_code=404)
    cfg_err = _redeem_config_error()
    if cfg_err is not None:
        return cfg_err
    parsed = _redeem_cookie_read(request.cookies.get(_REDEEM_COOKIE))
    if not parsed:
        return JSONResponse({"ok": False, "error": "no_redemption"}, status_code=401)
    code, sku = parsed
    product = products.get(sku)
    if not product:
        return JSONResponse({"ok": False, "error": "unknown_product"}, status_code=400)
    if not (PRIVATE_DIR / f"{job}.json").exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)

    # Atomic claim: only the winner proceeds; a used/in-flight code is rejected here.
    claimed = redeem_db.begin_redeem(code)
    if not claimed:
        return JSONResponse({"ok": False, "error": "code_unavailable"}, status_code=409)
    # From here on, ANY failure must release the code so it isn't burned.
    try:
        # ---- Digital: compose the clean file + sign a one-time download link ----
        if not product.physical:
            clean = _ensure_clean_png(job)
            if clean is None:
                redeem_db.release(code)
                return JSONResponse({"ok": False, "error": "export_failed"}, status_code=500)
            paid_marker = PRIVATE_DIR / f"{job}.paid"      # count it in admin stats, like /download
            if not paid_marker.exists():
                try:
                    paid_marker.write_text(str(int(time.time())), encoding="utf-8")
                except OSError:
                    pass
            redeem_db.complete_redeem(code, job_id=job, order_id=None,
                                      customer_email=(email or "").strip() or None)
            resp = JSONResponse({"ok": True, "kind": "digital",
                                 "download": _redeem_dl_link(code, job)})
            resp.delete_cookie(_REDEEM_COOKIE, path="/")
            _redeem_notify(product, code, order_id=None, email=email, recipient=None)
            return resp

        # ---- Physical: $0 paid order → the same Printful path the webhook uses --
        if not PRINTFUL_API_TOKEN:
            redeem_db.release(code)
            return JSONResponse({"ok": False, "error": "fulfillment_unconfigured"}, status_code=503)
        variant_id = products.resolve_variant_id(product, size)
        if variant_id is None and not product.bundle_items:
            redeem_db.release(code)
            return JSONResponse({"ok": False, "error": "missing_or_invalid_size",
                                 "sizes": list(product.size_variants.keys())
                                 if product.size_variants else []}, status_code=400)
        if product.bundle_items:
            variant_id = product.bundle_items[0][0]
        recipient = {
            "name": (name or "").strip(),
            "address1": (address1 or "").strip(),
            "address2": (address2 or "").strip(),
            "city": (city or "").strip(),
            "state_code": (state or "").strip(),
            "country_code": "US",
            "zip": (zip_code or "").strip(),
            "email": (email or "").strip(),
            "phone": (phone or "").strip(),
        }
        if not (recipient["name"] and recipient["address1"] and recipient["city"]
                and recipient["state_code"] and recipient["zip"]):
            redeem_db.release(code)
            return JSONResponse({"ok": False, "error": "incomplete_address"}, status_code=400)

        order_id = uuid.uuid4().hex[:16]
        # The synthetic session id is keyed on the FRESH per-attempt order_id (not the
        # code), so a retry after a released failure never collides with a leftover
        # pending row (orders.stripe_session_id is UNIQUE). The code — not this id — is
        # the double-spend guard, enforced by begin_redeem above.
        session_key = f"redeem:{order_id}"
        # price_cents=0: this order netted us nothing directly — the customer paid the
        # partner off-platform. The Orders dashboard shows Source=redeem:<sku>.
        orders_db.create_pending(
            order_id=order_id, stripe_session_id=session_key, job_id=job,
            sku=sku, size=size, variant_id=variant_id, price_cents=0,
            shipping_cents=0, currency=CURRENCY, ref=f"redeem:{sku}",
        )
        transitioned = orders_db.mark_paid(
            stripe_session_id=session_key, payment_intent="redemption",
            customer_email=recipient["email"] or None, recipient=recipient,
        )
        if not transitioned:
            # Fresh session id should always transition; if it didn't, something is off —
            # release the code so the customer can retry rather than burning it.
            redeem_db.release(code)
            return JSONResponse({"ok": False, "error": "order_persist_failed"}, status_code=500)
        # Submit to Printful off the request thread, exactly like the webhook.
        import threading
        threading.Thread(target=_fulfill_with_printful,
                         args=(transitioned["id"], recipient), daemon=True).start()
        redeem_db.complete_redeem(code, job_id=job, order_id=order_id,
                                  customer_email=recipient["email"] or None)
        # The free high-res digital file that comes with every print. The code is now
        # 'used' for THIS job, so the same signed /redeem/download link works for it.
        resp = JSONResponse({"ok": True, "kind": "physical", "order_id": order_id,
                             "download": _redeem_dl_link(code, job)})
        resp.delete_cookie(_REDEEM_COOKIE, path="/")
        _redeem_notify(product, code, order_id=order_id, email=recipient["email"],
                       recipient=recipient)
        return resp
    except Exception as e:  # noqa: BLE001 — never burn a code on an unexpected error
        redeem_db.release(code)
        return JSONResponse({"ok": False, "error": "fulfill_failed", "detail": str(e)[:200]},
                            status_code=500)


@app.api_route("/redeem/download", methods=["GET", "HEAD"])
def redeem_download(job: str, code: str, exp: str, sig: str, fmt: str = "zip"):
    """Serve the redeemed digital keepsake, gated by an HMAC-signed, time-limited
    link and a check that the code was consumed for exactly this job.

    Default (`fmt=zip`) hands over the full 'digital everywhere' bundle — the print
    master plus phone / desktop / square wallpapers and a read-me. `fmt=png` serves
    just the print master (fallback / print-only)."""
    if not REDEEM_ENABLED:
        raise HTTPException(status_code=404)
    if not _redeem_dl_ok(code, job, exp, sig):
        raise HTTPException(status_code=403, detail="invalid_or_expired_link")
    rec = redeem_db.get(code)
    if not rec or rec["status"] != "used" or rec.get("job_id") != job:
        raise HTTPException(status_code=403, detail="not_redeemed")
    if fmt != "png":
        bundle = _ensure_wallpaper_bundle(job)
        if bundle is not None:
            return FileResponse(str(bundle), media_type="application/zip",
                                filename=f"LovedInWords-Keepsake-{job}.zip")
        # bundle build failed — fall through to the single print PNG below.
    path = _ensure_clean_png(job)
    if path is None:
        return JSONResponse({"ok": False, "error": "export_failed"}, status_code=500)
    return FileResponse(str(path), media_type="image/png", filename=f"lovedinwords-{job}.png")


def _redeem_notify(product, code: str, *, order_id, email, recipient) -> None:
    """Best-effort admin-only 'redemption fulfilled' email so the operator sees
    partner/gift redemptions land. Never raises into the fulfillment path."""
    try:
        code_fmt = redeem_db.format_code(code)
        summary = {
            "product": f"Redemption claimed — {product.name}",
            "amount": "redeemed (no charge)",
            "email": email or "—",
            "ref": f"redemption · {code_fmt}",   # the code, so the admin can cross-reference
            "order_id": order_id or "",
            "shipping": recipient,
            "digital_included": not product.physical,
        }
        import threading
        threading.Thread(target=admin_mod.send_sale_email, args=(summary,), daemon=True).start()
    except Exception:  # noqa: BLE001
        pass


def _umami_event(name: str, data: Optional[dict] = None) -> None:
    """Fire a server-side Umami event (e.g. a confirmed purchase). Best-effort:
    swallows every error so analytics can never break a payment/fulfillment path.
    No-ops unless UMAMI_WEBSITE_ID is configured."""
    if not UMAMI_WEBSITE_ID:
        return
    try:
        import httpx
        httpx.post(
            f"{UMAMI_HOST}/api/send",
            json={
                "type": "event",
                "payload": {
                    "website": UMAMI_WEBSITE_ID,
                    "hostname": UMAMI_HOSTNAME,
                    "url": "/success",
                    "name": name,
                    "data": data or {},
                },
            },
            # Umami's collector requires a User-Agent or it rejects the event.
            headers={"User-Agent": "Typortrait-Server/1.0", "Content-Type": "application/json"},
            timeout=4.0,
        )
    except Exception:  # noqa: BLE001
        pass


def _social_capi_event(event_id: str, amount_cents: int, currency: str) -> None:
    """Fire server-side Meta + Pinterest Conversions API purchase events, best-effort.

    Unlike a client-side pixel, this works for a path with NO HTML thank-you page
    at all (the gallery's direct-to-file digital download goes straight from Stripe
    to a FileResponse) and isn't suppressible by an ad blocker or Safari ITP. Each
    platform is independently optional -- unset access token, no-op for that one.

    `event_id` should be the same id the client-side pixel (if any fired on this
    sale too, e.g. the digital /success page) used for its Purchase event, so Meta/
    Pinterest DEDUPE the two instead of double-counting one sale as two conversions.
    """
    value = round((amount_cents or 0) / 100.0, 2)
    cur = (currency or "usd").upper()
    try:
        import time as _time
        import httpx
        now = int(_time.time())
        if META_PIXEL_ID and META_CAPI_ACCESS_TOKEN:
            try:
                httpx.post(
                    f"https://graph.facebook.com/v19.0/{META_PIXEL_ID}/events",
                    params={"access_token": META_CAPI_ACCESS_TOKEN},
                    json={"data": [{
                        "event_name": "Purchase",
                        "event_time": now,
                        "event_id": event_id,
                        "action_source": "website",
                        "custom_data": {"value": value, "currency": cur},
                    }]},
                    timeout=4.0,
                )
            except Exception:  # noqa: BLE001
                pass
        if PINTEREST_AD_ACCOUNT_ID and PINTEREST_CAPI_ACCESS_TOKEN:
            try:
                httpx.post(
                    f"https://api.pinterest.com/v5/ad_accounts/{PINTEREST_AD_ACCOUNT_ID}/events",
                    headers={"Authorization": f"Bearer {PINTEREST_CAPI_ACCESS_TOKEN}"},
                    json={"data": [{
                        "event_name": "checkout",
                        "action_source": "web",
                        "event_time": now,
                        "event_id": event_id,
                        "custom_data": {"value": str(value), "currency": cur},
                    }]},
                    timeout=4.0,
                )
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass


# Persistent dedupe markers so the `purchase` conversion fires exactly once per
# Stripe session no matter which completion path confirms the sale first
# (webhook, the /order/{id} polling fallback, or the digital /success page) and
# no matter how many times those pages are reloaded. Lives under data/ (the
# volume-mounted dir) so it survives restarts.
_PURCHASE_TRACK_DIR = DATA_DIR / "purchase_events"
_SALE_NOTIFY_DIR = DATA_DIR / "sale_notified"


def _notify_sale(sess: dict, order: Optional[dict]) -> None:
    """On a paid checkout: (1) force the customer's Stripe receipt by setting
    receipt_email on the PaymentIntent (so it sends regardless of the dashboard
    setting), and (2) email the admin a 'you made a sale' alert. Deduped per
    session; the network I/O runs off the webhook response thread. Best-effort --
    never raises into the payment path."""
    sid = sess.get("id") or ""
    if not sid:
        return
    try:
        import hashlib
        _SALE_NOTIFY_DIR.mkdir(parents=True, exist_ok=True)
        marker = _SALE_NOTIFY_DIR / (hashlib.sha256(sid.encode("utf-8")).hexdigest()[:32] + ".txt")
        if marker.exists():
            return
        marker.write_text("1", encoding="utf-8")
    except Exception:  # noqa: BLE001
        return
    email = (sess.get("customer_details") or {}).get("email")
    pi = sess.get("payment_intent")
    meta = sess.get("metadata") or {}
    sku = meta.get("sku")
    prod = products.get(sku) if sku else None
    amt = sess.get("amount_total")
    summary = {
        "product": (prod.name if prod else (sku or "High-res digital download")),
        "amount": (f"{amt/100:.2f} {(sess.get('currency') or 'usd').upper()}"
                   if isinstance(amt, (int, float)) else ""),
        "email": email,
        "ref": meta.get("ref"),
        "order_id": (order or {}).get("id") or meta.get("order_id"),
        "shipping": _recipient_from_session(sess),
        "digital_included": bool(prod and prod.physical),
    }

    def _bg():
        if pi and email and STRIPE_SECRET_KEY:
            try:
                import stripe
                stripe.api_key = STRIPE_SECRET_KEY
                stripe.PaymentIntent.modify(pi, receipt_email=email)
            except Exception:  # noqa: BLE001
                pass
        try:
            admin_mod.send_sale_email(summary)
        except Exception:  # noqa: BLE001
            pass
    import threading
    threading.Thread(target=_bg, daemon=True).start()


def _fav_links(brand: str = "typortrait") -> str:
    """Favicon <link> tags for a server-rendered page. `brand` maps to the studio
    favicon set at /static/favicons/{brand}/; an unknown brand -> generic typortrait.
    "pawsinwords" was missing from this allow-list (2026-09-04) despite a real, complete
    favicon set already existing on disk at static/favicons/pawsinwords/ -- every
    existing caller that passes a _site_brand()/_trust_brand() "fav" value through here
    was silently falling back to the generic Typortrait icon on PawsInWords.com, not
    just the new /examples pages this fix was made for."""
    b = brand if brand in ("typortrait", "lovedinwords", "everloved", "faithinwords", "pawsinwords") else "typortrait"
    p = f"/static/favicons/{b}"
    return (f"<link rel='icon' type='image/svg+xml' href='{p}/favicon.svg'>"
            f"<link rel='icon' type='image/png' sizes='32x32' href='{p}/favicon-32.png'>"
            f"<link rel='apple-touch-icon' href='{p}/apple-touch-icon.png'>"
            f"<link rel='icon' href='{p}/favicon.ico' sizes='any'>")


# Server-side brand registry for the server-RENDERED pages (order status, saved
# portrait, expiry). Mirrors the studio's client BRANDS: a brand id (from a job's
# recipe) or the request host resolves to a display name, home URL, and favicon set.
_SITE_BRANDS = {
    "lovedinwords": ("Loved in Words", "https://lovedinwords.com", "lovedinwords"),
    "keepsake":     ("Loved in Words", "https://lovedinwords.com", "lovedinwords"),
    "everloved":    ("Ever Loved",     "https://everloved.com",    "everloved"),
    "faithinwords": ("Faith in Words", "https://faithinwords.com", "faithinwords"),
    "pawsinwords":  ("Paws in Words",  "https://pawsinwords.com",  "pawsinwords"),
}


def _site_brand(brand_id: str = "", host: str = "") -> dict:
    """Display name / home URL / favicon slug for a server-rendered page — from a
    recipe brand id first, else the request host. Falls back to Typortrait so the
    generic studio is unaffected."""
    bid = (brand_id or "").strip().lower()
    if bid in _SITE_BRANDS:
        n, h, f = _SITE_BRANDS[bid]
        return {"name": n, "home": h, "fav": f}
    hh = (host or "").split(":")[0].replace("www.", "").lower()
    if hh:
        for n, h, f in _SITE_BRANDS.values():
            if hh in h:
                return {"name": n, "home": h, "fav": f}
    return {"name": "Typortrait", "home": "https://typortrait.com", "fav": "typortrait"}


def _recipe_brand(job: str) -> str:
    """The brand id stored in a job's recipe ('' if unknown/purged)."""
    try:
        return str(json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8")).get("brand") or "")
    except Exception:  # noqa: BLE001
        return ""


def _stmt_desc(brand_name: str) -> str:
    """A Stripe card statement descriptor from a brand name (<=22 chars, letters/
    digits/spaces) so a buyer's card statement shows the brand they bought from."""
    d = re.sub(r"[^A-Za-z0-9 ]", "", (brand_name or "Typortrait")).strip().upper()
    return d[:22] or "TYPORTRAIT"


def _create_checkout(desc: str, **kwargs):
    """Create a Stripe Checkout Session, tagging it with a brand statement descriptor
    when the account permits it. If the account restricts custom descriptors, retry
    once without so a purchase is never broken by this nicety."""
    import stripe
    if desc:
        try:
            return stripe.checkout.Session.create(
                payment_intent_data={"statement_descriptor": desc}, **kwargs)
        except stripe.error.InvalidRequestError:
            pass
    return stripe.checkout.Session.create(**kwargs)


def _make_another(job: str) -> tuple:
    """(href, label) for the post-purchase 'make another' link, preserving the
    buyer's brand: Loved in Words -> branded studio + 'Make another Tribute
    Portrait'; generic -> plain studio + 'Make another Typortrait'. The href is
    relative, so it stays on whatever host (staging/app) the buyer is on."""
    try:
        brand = str(json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8")).get("brand") or "")
    except Exception:  # noqa: BLE001
        brand = ""
    if brand == "lovedinwords":
        return ("/static/index.html?brand=lovedinwords", "Make another Tribute Portrait")
    if brand:
        from urllib.parse import quote
        name = _checkout_brand(brand)["name"]   # Paws in Words / Faith in Words / …
        label = "Make another Typortrait" if name == "Typortrait" else f"Make another {name} portrait"
        return (f"/static/index.html?brand={quote(brand, safe='')}", label)
    return ("/static/index.html", "Make another Typortrait")


def _track_purchase_once(
    session_id: str,
    *,
    sku: Optional[str] = None,
    amount_cents: Optional[int] = None,
    currency: Optional[str] = None,
    source: Optional[str] = None,
) -> None:
    """Record a completed sale exactly once, deduped per Stripe session.

    Two things happen here, both idempotent via a single persisted marker:
      1. The sale is written to our own ledger (data/purchase_events/<hash>.txt as
         a small JSON record: ts, sku, amount, currency, source). This powers the
         admin "Referral sales" report — owned by us, independent of analytics.
      2. The ad-blocker-proof Umami `purchase` conversion is fired, if configured.

    Sales complete through several paths (webhook, /order poll, digital /success),
    so every path calls this; the marker guarantees a single record + event. Any
    missing detail is pulled from Stripe. Best-effort: never raises into a
    payment/fulfillment path."""
    if not session_id:
        return
    try:
        import hashlib
        import time as _time
        _PURCHASE_TRACK_DIR.mkdir(parents=True, exist_ok=True)
        marker = _PURCHASE_TRACK_DIR / (
            hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32] + ".txt"
        )
        if marker.exists():
            return
        # Fill in anything the caller didn't supply (e.g. the digital /success
        # page only has the session id) straight from Stripe.
        if amount_cents is None or sku is None or currency is None or source is None:
            try:
                import stripe
                stripe.api_key = STRIPE_SECRET_KEY
                sess = _stripe_to_dict(stripe.checkout.Session.retrieve(session_id))
                meta = sess.get("metadata") or {}
                if amount_cents is None:
                    amount_cents = sess.get("amount_total")
                if currency is None:
                    currency = sess.get("currency")
                if sku is None:
                    sku = meta.get("sku")
                if source is None:
                    source = meta.get("ref")        # referral/source tag (e.g. everloved)
            except Exception:  # noqa: BLE001
                pass
        rec = {
            "ts": int(_time.time()),
            "sku": sku or "digital",
            "amount_cents": int(amount_cents or 0),
            "currency": (currency or CURRENCY or "usd").lower(),
            "source": (source or "direct"),
        }
        # Claim the marker BEFORE emitting so a concurrent caller can't double-fire.
        # The JSON record doubles as the dedup marker (older markers held just "1").
        marker.write_text(json.dumps(rec), encoding="utf-8")
    except Exception:  # noqa: BLE001
        return
    if UMAMI_WEBSITE_ID:
        _umami_event("purchase", {
            "revenue": round(rec["amount_cents"] / 100.0, 2),
            "currency": rec["currency"],
            "sku": rec["sku"],
            "source": rec["source"],               # so referred sales (any sku) are countable
        })
    # Never feed a memorial-brand sale (LovedInWords/EverLoved) to Meta/Pinterest ad
    # retargeting -- same principle as /success dropping the "feature on social" ask
    # for that flow: building an ad audience off a grieving family's purchase is off-key
    # regardless of platform. First-party revenue tracking (above) is unaffected.
    if not products.is_memorial_channel(rec["source"]):
        # session_id as the event_id: if a client-side pixel ALSO fires this same sale's
        # Purchase event (see /success), Meta/Pinterest dedupe the two via that shared id
        # instead of double-counting one sale as two conversions.
        _social_capi_event(session_id, rec["amount_cents"], rec["currency"])


@app.post("/webhook/stripe")
async def webhook_stripe(request: Request, stripe_signature: Optional[str] = Header(None)):
    """Stripe -> us. On checkout.session.completed for a physical order, mark the
    order paid (idempotent) and submit it to Printful. Signature verified via
    STRIPE_WEBHOOK_SECRET; without a secret the body is trusted (dev only)."""
    payload = await request.body()
    if STRIPE_WEBHOOK_SECRET:
        import stripe
        stripe.api_key = STRIPE_SECRET_KEY
        try:
            event = _stripe_to_dict(stripe.Webhook.construct_event(
                payload, stripe_signature or "", STRIPE_WEBHOOK_SECRET,
            ))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"bad_signature: {e}")
    else:
        try:
            event = json.loads(payload.decode("utf-8"))
        except Exception:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="bad_payload")

    if event.get("type") != "checkout.session.completed":
        return JSONResponse({"ok": True, "ignored": event.get("type")})

    sess = (event.get("data") or {}).get("object") or {}
    if sess.get("payment_status") != "paid":
        return JSONResponse({"ok": True, "ignored": "not_paid"})

    recipient = _recipient_from_session(sess)
    transitioned = orders_db.mark_paid(
        stripe_session_id=sess.get("id") or "",
        payment_intent=sess.get("payment_intent"),
        customer_email=(sess.get("customer_details") or {}).get("email"),
        recipient=recipient,
    )
    if transitioned and recipient and transitioned.get("variant_id"):
        import threading
        # Off the webhook: fulfillment composes a high-res file (~30-45s) which would
        # blow Stripe's ~10s webhook timeout. The webhook returns immediately.
        threading.Thread(target=_fulfill_with_printful,
                         args=(transitioned["id"], recipient), daemon=True).start()
    else:
        # Digital purchase: start composing the print file now, so by the time the buyer's
        # browser reaches /success it is finished or nearly so (see _warm_digital_files).
        _wjob = re.sub(r"[^A-Za-z0-9_-]", "", str((sess.get("metadata") or {}).get("job") or ""))[:40]
        if _wjob and not str(_wjob).startswith(("gallery", "bundle")) and (PRIVATE_DIR / f"{_wjob}.json").exists():
            _warm_digital_files(_wjob)

    # Reliable, ad-blocker-proof conversion event to Umami. Deduped against the
    # synchronous /order and /success paths so the sale is counted exactly once.
    meta = sess.get("metadata") or {}
    _track_purchase_once(
        sess.get("id") or "",
        sku=meta.get("sku") or ("print" if (transitioned or {}).get("variant_id") else "digital"),
        amount_cents=sess.get("amount_total"),
        currency=sess.get("currency"),
        source=meta.get("ref"),
    )
    # Customer receipt (force Stripe to send one) + admin sale-notification email.
    _notify_sale(sess, transitioned)
    return JSONResponse({"ok": True})


def _reel_caption(brand_id: str) -> str:
    """A ready-to-paste social caption for the reel — brand-voiced, with hashtags and the
    brand's own URL for attribution. Removes the #1 friction to posting a share."""
    dom = {"lovedinwords": "LovedInWords.com", "everloved": "EverLoved.com",
           "faithinwords": "FaithInWords.com", "pawsinwords": "PawsInWords.com"}.get(brand_id, "Typortrait.com")
    if brand_id == "pawsinwords":
        return ("Made from the words that describe my best friend. \U0001F43E\n"
                "#petsofinstagram #dogsofinstagram #catsofinstagram #petportrait · " + dom)
    if brand_id == "lovedinwords":
        return ("Made from the words we used to describe them. \U0001F90D\n"
                "#inlovingmemory #memorial #keepsake · " + dom)
    if brand_id == "faithinwords":
        return ("Made from the words of my faith. ✝\n"
                "#faith #scripture #christianart · " + dom)
    return ("Made from the words that describe someone I love.\n"
            "#wordart #portrait · " + dom)


# Shared inline styles + copy JS for the "caption to paste" box, dropped into any reel-ready UI.
def _caption_box_html(caption: str) -> str:
    safe = caption.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        '<div style="margin-top:14px;text-align:left">'
        '<div style="font-size:12px;color:#6b7280;margin-bottom:6px">Caption &mdash; tap to copy, then paste into TikTok / Instagram</div>'
        '<div id="rlCap" style="white-space:pre-wrap;background:#f6f5f2;border:1px solid #e6e3dc;border-radius:10px;'
        'padding:11px 13px;font-size:13.5px;line-height:1.5;color:#16203a">' + safe + '</div>'
        '<button class="btn ghost" id="rlCapBtn" type="button" style="margin-top:9px">Copy caption</button>'
        '</div>'
    )


_CAPTION_COPY_JS = (
    'var rlCapBtn=document.getElementById("rlCapBtn");'
    'if(rlCapBtn){rlCapBtn.onclick=function(){var t=document.getElementById("rlCap").innerText;'
    'function done(){rlCapBtn.textContent="Copied \\u2713";setTimeout(function(){rlCapBtn.textContent="Copy caption";},1800);}'
    'if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(t).then(done,done);}'
    'else{var ta=document.createElement("textarea");ta.value=t;document.body.appendChild(ta);ta.select();try{document.execCommand("copy");}catch(e){}ta.remove();done();}};}'
)


def _reel_maker_block(job: str, session_id: str) -> str:
    """Self-contained 'Make a reel' card (HTML + scoped CSS + JS) for any paid
    job. Identical dual-consent flow and /reel call as the digital success
    page, so print buyers get the exact same reel ability and authorizations.
    Portable: carries its own styles so it can drop into any page chrome."""
    j = json.dumps(job)
    s = json.dumps(session_id)
    # Memorial brand (Loved in Words): tribute-video framing, and DROP the
    # "feature on our social channels" ask. Brand from the job's stored ref.
    _ref = ""
    try:
        _ref = str(json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8")).get("brand") or "")
    except Exception:  # noqa: BLE001
        _ref = ""
    _rn = _checkout_brand(_ref)["name"]   # brand name for the share sheet
    if _ref == "lovedinwords":
        reel_title = "Create a tribute video"
        reel_sub = "Turn the portrait into a short remembrance video — their face forming from your words — to keep or share with family."
        personal_label = "Yes, I’ll share this video for personal use."
        reel_btn = "Make the tribute video"
        ready_label = "Your tribute video is ready."
        share_label = "Share video"
        making_label = "Making the tribute video… (~30s)"
        ct_html = ""
    else:
        reel_title = "Make a reel from your portrait"
        reel_sub = "Turn it into a short 9:16 video — the dissolve, your words, and the finished portrait — perfect for sharing."
        personal_label = "Yes, I’ll share my reel for personal use."
        reel_btn = "Make my reel"
        ready_label = "Your reel is ready."
        share_label = "Share reel"
        making_label = "Making your reel… (~30s)"
        ct_html = ('<label class="rl-chk"><input type="checkbox" id="ct"> '
                   '<span>Optional: Allow Typortrait to feature this reel on our own social channels '
                   '(<a href="/terms" target="_blank" rel="noopener">terms</a>). You can revoke any time by emailing us.</span></label>')
    return (
        '<style>'
        '.rl-divider{height:1px;background:#ece9e3;margin:24px 0 18px}'
        '.rl-h{font-family:Inter,-apple-system,BlinkMacSystemFont,sans-serif;color:#0d1b3a;font-size:19px;margin:0 0 6px}'
        '.rl-sub{color:#6b7280;font-size:14px;line-height:1.5;margin:0 0 14px}'
        '.rl-chk{display:flex;gap:9px;align-items:flex-start;font-size:13.5px;color:#16203a;'
        'line-height:1.45;margin:10px 0;text-align:left;cursor:pointer}'
        '.rl-chk input{margin-top:2px;width:17px;height:17px;flex:0 0 auto;accent-color:#0d1b3a}'
        '.rl-chk a{color:#0d1b3a;font-weight:600}'
        '.btn.ghost{background:#fff;color:#0d1b3a;border:1.5px solid #0d1b3a}'
        '.btn:disabled{opacity:.7}'
        '#mk,#rlOut .btn{display:block;width:100%;text-align:center;margin-top:10px}'
        '.rl-spin{display:inline-block;width:14px;height:14px;margin-right:8px;border-radius:50%;'
        'border:2px solid rgba(255,255,255,.4);border-top-color:#fff;vertical-align:-2px;animation:rlsp .8s linear infinite}'
        '@keyframes rlsp{to{transform:rotate(360deg)}}'
        '</style>'
        '<div class="rl-divider"></div>'
        '<h2 class="rl-h">' + reel_title + '</h2>'
        '<p class="rl-sub">' + reel_sub + '</p>'
        '<label class="rl-chk"><input type="checkbox" id="cp"> '
        '<span>' + personal_label + '</span></label>'
        + ct_html +
        '<button class="btn" id="mk" disabled>' + reel_btn + '</button>'
        '<div id="rlOut" style="display:none">'
        '<p class="rl-sub" id="rlSub" style="margin-top:14px">' + ready_label + '</p>'
        '<a class="btn" id="rlMp4" download="typortrait-reel.mp4" style="display:none">Download MP4</a>'
        '<a class="btn ghost" id="rlGif" download="typortrait-reel.gif">Download GIF</a>'
        '<button class="btn ghost" id="rlSh" style="display:none">' + share_label + '</button>'
        + _caption_box_html(_reel_caption(_ref)) +
        '</div>'
        '<script>(function(){'
        'var job=' + j + ',sid=' + s + ',o=location.origin;'
        'var shareUrl=o+"/p/"+job;'
        'var cp=document.getElementById("cp"),ct=document.getElementById("ct"),mk=document.getElementById("mk");'
        'var rlOut=document.getElementById("rlOut"),rlSub=document.getElementById("rlSub");'
        'var rlGif=document.getElementById("rlGif"),rlMp4=document.getElementById("rlMp4"),rlSh=document.getElementById("rlSh");'
        + _CAPTION_COPY_JS +
        'cp.onchange=function(){mk.disabled=!cp.checked;};'
        'mk.onclick=function(){if(!cp.checked)return;'
        'mk.disabled=true;mk.innerHTML=\'<span class="rl-spin"></span>' + making_label + '\';'
        'var fd=new FormData();fd.append("job",job);fd.append("session_id",sid);'
        'fd.append("personal_consent",cp.checked?"on":"");'
        'fd.append("typortrait_consent",(ct&&ct.checked)?"on":"");'
        'fetch("/reel",{method:"POST",body:fd}).then(function(r){return r.json();}).then(function(j){'
        'if(!j||!j.ok){mk.disabled=false;mk.innerHTML=' + json.dumps(reel_btn) + ';'
        'rlSub.textContent="Sorry, that didn\\u2019t work: "+((j&&(j.detail||j.error))||"please try again.");'
        'rlOut.style.display="block";return;}'
        'mk.style.display="none";rlOut.style.display="block";'
        'rlSub.textContent=j.typortrait_share?"Your reel is ready. Thanks \\u2014 we\\u2019ll review it before posting on our channels.":' + json.dumps(ready_label) + ';'
        'rlGif.href=j.gif_url;'
        'if(j.mp4_url){rlMp4.href=j.mp4_url;rlMp4.style.display="inline-block";}'
        'var mob=(window.matchMedia&&matchMedia("(pointer:coarse)").matches)||/Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent||"");'
        'if(mob&&navigator.canShare){rlSh.style.display="inline-block";rlSh.onclick=function(){'
        'var u=j.mp4_url||j.gif_url;var nm=j.mp4_url?"typortrait-reel.mp4":"typortrait-reel.gif";'
        'var mt=j.mp4_url?"video/mp4":"image/gif";'
        'fetch(u).then(function(r){return r.blob();}).then(function(bl){'
        'var f=new File([bl],nm,{type:mt});'
        'if(navigator.canShare({files:[f]}))return navigator.share({title:' + json.dumps(_rn) + ',text:' + json.dumps(f"Made from our words — with {_rn}.") + ',url:shareUrl,files:[f]});'
        'throw 0;}).catch(function(){if(navigator.clipboard){navigator.clipboard.writeText(shareUrl);rlSh.textContent="Link copied";}});};}'
        '}).catch(function(){mk.disabled=false;mk.innerHTML=' + json.dumps(reel_btn) + ';'
        'rlSub.textContent="Network error \\u2014 please try again.";rlOut.style.display="block";});};'
        '})();</script>'
    )


@app.get("/order/{order_id}", response_class=HTMLResponse)
def order_status(request: Request, order_id: str, session_id: Optional[str] = None):
    """Customer-facing order status page (physical print orders land here from
    Stripe's success_url)."""
    o = orders_db.get(order_id)
    if not o:
        raise HTTPException(status_code=404, detail="unknown_order")
    _b = _site_brand(host=request.headers.get("host", ""))

    # If we arrived from Stripe success and the webhook hasn't fired yet, poll
    # Stripe directly so the customer sees a confirmed state instead of "pending
    # payment". (Webhooks are async and can lag a few seconds.)
    if session_id and o["status"] == "pending_payment" and STRIPE_SECRET_KEY:
        try:
            import stripe
            stripe.api_key = STRIPE_SECRET_KEY
            sess = _stripe_to_dict(stripe.checkout.Session.retrieve(session_id))
            if sess.get("payment_status") == "paid":
                recipient = _recipient_from_session(sess)
                transitioned = orders_db.mark_paid(
                    stripe_session_id=sess.get("id"),
                    payment_intent=sess.get("payment_intent"),
                    customer_email=(sess.get("customer_details") or {}).get("email"),
                    recipient=recipient,
                )
                if transitioned and recipient and transitioned.get("variant_id"):
                    import threading
                    threading.Thread(target=_fulfill_with_printful,
                                     args=(transitioned["id"], recipient), daemon=True).start()
                # Conversion event: this synchronous path is what completes most
                # physical sales when the webhook isn't delivered. Deduped so a
                # later webhook can't double-count.
                _track_purchase_once(
                    sess.get("id") or session_id or "",
                    sku=(sess.get("metadata") or {}).get("sku")
                    or ("print" if (transitioned or {}).get("variant_id") else "digital"),
                    amount_cents=sess.get("amount_total"),
                    currency=sess.get("currency"),
                    source=(sess.get("metadata") or {}).get("ref"),
                )
                o = orders_db.get(order_id)
        except Exception:  # noqa: BLE001
            pass

    product = products.get(o["sku"])
    name = product.name if product else o["sku"]
    # Gallery orders carry a "gallery:<item>" sentinel job_id (fixed art, no recipe),
    # so the personalized download/reel/'make another' don't apply — swap them out.
    is_gallery = str(o["job_id"]).startswith("gallery:")
    is_bundle = str(o["job_id"]).startswith("bundle:")            # curated collection set (digital ZIP)
    gallery_item = str(o["job_id"]).split(":", 1)[1] if is_gallery else ""
    bundle_id = str(o["job_id"]).split(":", 1)[1] if is_bundle else ""
    if is_gallery or is_bundle:
        studio_href, studio_label = ("/gallery", "Browse the gallery")
    else:
        studio_href, studio_label = _make_another(o["job_id"])   # 'make another' keeps the buyer's brand + name
    status_msg = {
        "pending_payment": "Waiting for payment confirmation…",
        "paid": "Payment received. Preparing your order for fulfillment…",
        "fulfilling": f"We've sent your {_b['name']} portrait to the press. You'll get an email when it ships.",
        "shipped": "Your order has shipped!",
        "delivered": "Delivered. Thank you!",
        "error": "We hit a snag fulfilling this order. We'll be in touch — please reply to your receipt.",
    }.get(o["status"], o["status"])

    tracking_html = ""
    if o.get("tracking_url"):
        tracking_html = (
            f'<p><a class="btn" href="{o["tracking_url"]}" target="_blank" rel="noopener">'
            f'Track your shipment</a></p>'
        )

    download_html = ""
    if o["status"] in ("paid", "fulfilling", "shipped", "delivered") and session_id:
        if is_bundle:
            dl = f'/gallery/bundle/download?bundle={bundle_id}&session_id={session_id}'
        elif is_gallery:
            dl = f'/gallery/download?item={gallery_item}&session_id={session_id}'
        else:
            dl = f'/download?job={o["job_id"]}&fmt=png&session_id={session_id}'
        if is_bundle:
            download_html = (f'<p><a class="btn" href="{dl}">Download your collection (ZIP)</a></p>'
                             '<p class="muted" style="margin-top:6px">Every portrait in the set, '
                             'high-resolution and watermark-free.</p>')
        elif o["sku"] == "digital":
            download_html = f'<p><a class="btn" href="{dl}">Download your PNG</a></p>'
        else:
            # Every print also comes with the high-res digital file — the same
            # clean PNG we send to the press. The /download paywall already
            # verifies this physical order's paid Stripe session, so no extra
            # checkout is needed.
            download_html = (
                '<div class="status" style="margin-top:14px">'
                '<strong>Your digital file is included — free.</strong><br>'
                '<span class="muted">The same high-resolution, watermark-free image '
                'we’re printing for you — yours to keep, reprint, or share.</span>'
                f'<p style="margin-bottom:0"><a class="btn" href="{dl}">'
                'Download your high-res file</a></p></div>'
            )

    # Print buyers get the same reel ability + authorizations as digital buyers.
    # /reel verifies this order's paid Stripe session, so the flow is identical.
    # (Gallery orders are fixed art with no source recipe -> no reel.)
    reel_html = ""
    if not is_gallery and o["status"] in ("paid", "fulfilling", "shipped", "delivered") and session_id:
        reel_html = _reel_maker_block(o["job_id"], session_id)

    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
{_fav_links(_b['fav'])}
<title>{_b['name']} — Order {order_id}</title>
<link rel="stylesheet" href="/static/inter.css">
<style>
  *{{box-sizing:border-box}}
  body{{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
       background:#faf9f7;color:#16203a;margin:0;padding:24px;display:flex;justify-content:center}}
  .card{{background:#fff;border:1px solid #ece9e3;border-radius:20px;
        box-shadow:0 10px 40px rgba(20,30,60,.10);padding:28px;max-width:520px;width:100%}}
  h1{{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#0d1b3a;margin:0 0 4px}}
  .muted{{color:#6b7280;font-size:14px}}
  dl{{margin:18px 0;display:grid;grid-template-columns:auto 1fr;gap:8px 16px;font-size:15px}}
  dt{{color:#6b7280}}
  .status{{background:#f3f5fa;border-radius:12px;padding:14px 16px;margin-top:18px}}
  .btn{{display:inline-block;background:#0d1b3a;color:#fff;text-decoration:none;
        border-radius:999px;padding:12px 18px;font-weight:600;margin-top:12px}}
</style></head><body>
<div class="card">
  <h1>Thank you</h1>
  <div class="muted">Order #{order_id}</div>
  <dl>
    <dt>Item</dt><dd>{name}{(' — ' + o['size']) if o.get('size') else ''}</dd>
    <dt>Total</dt><dd>${(o['price_cents'] + o['shipping_cents']) / 100:.2f} {o['currency'].upper()}</dd>
    <dt>Status</dt><dd>{o['status'].replace('_', ' ')}</dd>
  </dl>
  <div class="status">{status_msg}</div>
  {tracking_html}
  {download_html}
  {reel_html}
  <p class="muted" style="margin-top:24px">
    Bookmark this page to check on your order, or reply to your receipt email
    if anything looks off.
  </p>
  <p><a href="{studio_href}">{studio_label} →</a></p>
</div></body></html>"""
    return HTMLResponse(body)


def _session_paid(session_id: str, job: str) -> bool:
    """True if `session_id` is a paid Stripe session for `job`."""
    if not STRIPE_SECRET_KEY:
        return False
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    try:
        sess = stripe.checkout.Session.retrieve(session_id)
    except Exception:  # noqa: BLE001
        return False
    meta = getattr(sess, "metadata", None)
    return (getattr(sess, "payment_status", None) == "paid"
            and (getattr(meta, "job", None) if meta is not None else None) == job)


# Bumped whenever the consent copy on the success page materially changes,
# so every stored consent record points at the exact wording the user saw.
CONSENT_TEXT_VERSION = "v1-2026-05"


def _make_square_crop_jpeg(src_path, dst_path) -> bool:
    """Center-crop the source upload to a 1:1 JPEG for use as the reel's
    'before' frame. Honors EXIF rotation so phone photos aren't sideways."""
    try:
        from PIL import Image, ImageOps
        with Image.open(str(src_path)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s))
            im.thumbnail((1080, 1080), Image.LANCZOS)
            im.save(str(dst_path), "JPEG", quality=88, optimize=True)
        return True
    except Exception:  # noqa: BLE001
        return False


@app.post("/reel")
def make_reel(
    job: str = Form(...),
    session_id: str = Form(...),
    personal_consent: str = Form(""),
    typortrait_consent: str = Form(""),
) -> JSONResponse:
    """Generate a shareable reel (GIF + MP4 when ffmpeg is present) from a
    paid job. Records the user's dual-consent decision.

    - `personal_consent` (required): the user confirms they will share the
      reel themselves for personal use.
    - `typortrait_consent` (optional, off by default): grants Typortrait a
      revocable license to feature the reel on its own social channels.
    """
    import os, sys, time
    if not _session_paid(session_id, job):
        return JSONResponse({"ok": False, "error": "not_paid"}, status_code=402)
    if (personal_consent or "").lower() not in ("on", "true", "1", "yes"):
        return JSONResponse({"ok": False, "error": "consent_required"}, status_code=400)

    recipe_path = PRIVATE_DIR / f"{job}.json"
    src_path = PRIVATE_DIR / f"{job}.src"
    portrait_path = PRIVATE_DIR / f"{job}.png"
    if not recipe_path.exists() or not src_path.exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    if not portrait_path.exists():
        # The high-res PNG is composed lazily on the first paid /download or
        # Printful fetch. A print buyer can reach the reel maker before either
        # has run, so compose it on demand here (idempotent). Only if that
        # still fails do we surface a clear retry.
        try:
            _ensure_clean_png(job)
        except Exception:  # noqa: BLE001
            pass
    if not portrait_path.exists():
        return JSONResponse(
            {"ok": False, "error": "portrait_not_ready",
             "detail": "Your portrait is still being prepared — please wait a few seconds and try again."},
            status_code=409,
        )

    try:
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "bad_recipe"}, status_code=500)
    # The recipe persists the raw user-typed string in `text`; parse it the
    # same way the render endpoint does to recover the word list.
    words = _parse_words(recipe.get("text"), None)
    if not words:
        return JSONResponse({"ok": False, "error": "no_words"}, status_code=400)

    gif_path = OUTPUTS_DIR / f"{job}_reel.gif"
    mp4_path = OUTPUTS_DIR / f"{job}_reel.mp4"

    tools_dir = STATIC_DIR.parent / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    try:
        from reel_template import build_reel  # type: ignore
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "reel_import_failed", "detail": str(e)}, status_code=500)

    try:
        _brand_id = str(recipe.get("brand") or "")
        _memorial = _brand_id == "lovedinwords"
        # Both brands present the portrait inside a real framed-on-a-desk scene,
        # tonally matched: Loved in Words gets the candle-lit memorial scene; every
        # other subject (pets, weddings, graduates) gets a brighter, candle-free
        # desk so the mood fits. Same fixed 4:5 mat opening; credit per brand.
        _scene = (STATIC_DIR / "everloved" / "scene-desk.jpg") if _memorial else (STATIC_DIR / "scene-desk-plain.jpg")
        # Credit stamped on the reel = the attribution URL every viewer sees. MUST be the
        # brand's own domain, or a shared/viral pet reel drives traffic to typortrait.com.
        _credit = {
            "lovedinwords": "LovedInWords.com", "everloved": "EverLoved.com",
            "faithinwords": "FaithInWords.com", "pawsinwords": "PawsInWords.com",
        }.get(_brand_id, "Typortrait.com")
        build_reel({
            "before": str(src_path),       # original photo, kept at its real aspect ratio
            "after":  str(portrait_path),
            "words":  words,
            "out":    str(gif_path),
            "aspect": "source",            # personal reel preserves the original aspect ratio
            "minimal": True,               # no CTA / promo captions — just a discreet credit
            "scene":  str(_scene) if _scene.exists() else None,
            "credit": _credit,
            "endcard": f"Make your own · {_credit}",   # final-hold CTA that drives shared views to the site
        })
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "reel_build_failed", "detail": str(e)}, status_code=500)

    # Convert GIF -> MP4 via the shared helper (same encoder as batch_reels.py).
    # If TYPO_REEL_AUDIO is set or tools/assets/reel_audio.mp3 exists, the MP4
    # ships with a music bed mixed at 0.45 volume with fade in/out, so the
    # silent-video downranking that TikTok / IG Reels apply isn't triggered.
    mp4_made = False
    try:
        from reel_template import convert_gif_to_mp4  # type: ignore
        audio_env = os.environ.get("TYPO_REEL_AUDIO", "").strip()
        if audio_env and Path(audio_env).exists():
            audio_path = audio_env
        else:
            default_audio = tools_dir / "assets" / "reel_audio.mp3"
            audio_path = str(default_audio) if default_audio.exists() else None
        mp4_made = convert_gif_to_mp4(str(gif_path), str(mp4_path), audio_path=audio_path)
    except Exception:  # noqa: BLE001
        mp4_made = False

    tp_consent = (typortrait_consent or "").lower() in ("on", "true", "1", "yes")
    try:
        (PRIVATE_DIR / f"{job}.consent.json").write_text(
            json.dumps({
                "job": job,
                "session_id": session_id,
                "personal_consent": True,
                "typortrait_share_consent": tp_consent,
                "consent_text_version": CONSENT_TEXT_VERSION,
                "ts": int(time.time()),
            }, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass

    # When the user opts in to Typortrait sharing, register the reel with the
    # review pipeline. The background scanner in app.admin picks it up and
    # emails the admin; the dashboard at /admin/reels surfaces it for the
    # full lifecycle (approve, posted, revoke).
    if tp_consent:
        try:
            admin_mod.init_review(job)
        except Exception:  # noqa: BLE001
            pass

    return JSONResponse({
        "ok": True,
        "gif_url": f"/outputs/{job}_reel.gif",
        "mp4_url": f"/outputs/{job}_reel.mp4" if mp4_made else None,
        "share_url": f"/p/{job}",
        "typortrait_share": tp_consent,
    })


@app.get("/success", response_class=HTMLResponse)
def success(job: str, session_id: str):
    """Post-payment page: confirms the purchase and offers both the high-res PNG
    and the vector SVG (one purchase unlocks the job)."""
    import html, json as _json
    from urllib.parse import quote
    paid = _session_paid(session_id, job) and (PRIVATE_DIR / f"{job}.json").exists()
    if paid:
        _warm_digital_files(job)   # no-op if the webhook already started it or it is on disk
    fav_brand = "typortrait"   # favicon brand; set to the job's brand below (memorial skins)
    show_ads = False   # Meta/Pinterest client pixel: never on for memorial, set below once paid+brand are known
    jq, sq = quote(job, safe=""), quote(session_id, safe="")
    png_url = f"/download?job={jq}&fmt=png&session_id={sq}"
    studio_href, studio_label = _make_another(job)   # 'make another' keeps the buyer's brand + name
    if paid:
        # Conversion event for digital sales (the primary revenue path, which
        # completes here rather than via the webhook). Deduped + revenue/sku
        # filled from Stripe, so a page refresh can't double-count.
        _track_purchase_once(session_id, sku="digital")
        # Memorial brand (Loved in Words): reframe the "reel" as a tribute video
        # and DROP the "feature on our social channels" ask -- marketing with a
        # grieving family's loved one is off-key. Brand is read from the job's
        # stored ref (set to the brand id when they came through that storefront).
        _ref = ""
        try:
            _ref = str(_json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8")).get("brand") or "")
        except Exception:  # noqa: BLE001
            _ref = ""
        is_memorial = _ref == "lovedinwords"
        # Broader than is_memorial above (which only drives the tribute-video wording):
        # everloved/keepsake are also memorial-channel refs and must never reach an ad pixel.
        show_ads = not products.is_memorial_channel(_ref)
        fav_brand = _ref or "typortrait"
        _brand_name = _checkout_brand(_ref)["name"]   # display name: Paws in Words / Loved in Words / Faith in Words / Typortrait
        if is_memorial:
            reel_noun = "tribute video"
            reel_title = "Create a tribute video"
            reel_sub = "Turn the portrait into a short remembrance video — their face forming from your words — to keep or share with family."
            personal_label = "Yes, I’ll share this video for personal use."
            reel_btn = "Make the tribute video"
            ready_label = "Your tribute video is ready."
            share_label = "Share video"
            making_label = "Making the tribute video… (~30s)"
            ct_html = ""
        else:
            reel_noun = "reel"
            reel_title = "Make a reel from your portrait"
            reel_sub = "Turn it into a short 9:16 video — the dissolve, your words, and the finished portrait — perfect for sharing."
            personal_label = "Yes, I’ll share my reel for personal use."
            reel_btn = "Make my reel"
            ready_label = "Your reel is ready."
            share_label = "Share reel"
            making_label = "Making your reel… (~30s)"
            ct_html = ('<label class="chk"><input type="checkbox" id="ct"> '
                       '<span>Optional: Allow Typortrait to feature this reel on our own social channels '
                       '(<a href="/terms" target="_blank" rel="noopener">terms</a>). You can revoke any time by emailing us.</span></label>')
        # Memorial card (brand-aware): a free print-ready prayer-card PDF for the
        # memorial skins, generated from the portrait's own words (recipe `text`).
        show_card = _ref in ("lovedinwords", "everloved")
        # Memorial skins deliver the free "digital everywhere" bundle (portrait +
        # phone/desktop/square wallpapers); the generic studio keeps the single PNG.
        if show_card:
            dl_url = f"/download?job={jq}&fmt=zip&session_id={sq}"
            dl_fname = f"{_bundle_label(job)}-Keepsake.zip"
            dl_h1 = f"Your {_brand_name} keepsake" if _brand_name != "Typortrait" else "Your keepsake"   # no premature "is ready" -- built on first download
            dl_btn = "Download your keepsake"
            dl_note = ("Your portrait &mdash; plus phone &amp; desktop wallpapers, so they&rsquo;re "
                       "with you everywhere. Watermark-free, print-quality.")
        else:
            dl_url = f"/download?job={jq}&fmt=zip&session_id={sq}"; dl_fname = f"{_bundle_label(job)}-Keepsake.zip"
            # Brand-specific, and no premature "is ready" -- the high-res file is composed on the
            # first /download request (the button shows "Preparing…" until it's actually built).
            dl_h1 = "Your Typortrait" if _brand_name == "Typortrait" else f"Your {_brand_name} portrait"
            dl_btn = "Download your files"
            dl_note = ("Your portrait &mdash; plus phone &amp; desktop wallpapers, all included. "
                       "Watermark-free, print-quality.")
        card_html = ""
        card_js = ""
        if show_card:
            card_html = (
                '<div class="divider"></div>'
                '<h2 class="reel-h">Make a memorial card</h2>'
                '<p class="sub reel-sub">A print-ready prayer card from their portrait &mdash; front &amp; back. Free with your download.</p>'
                '<div class="cdf">'
                '<input id="cdName" maxlength="60" placeholder="Full name" autocomplete="off" />'
                '<input id="cdDates" maxlength="40" placeholder="Dates (e.g. 1942 &ndash; 2026)" autocomplete="off" />'
                '</div>'
                '<div class="cdlab">Choose a layout</div>'
                '<div class="cdthumbs" id="cdThumbs">'
                '<button type="button" class="cdthumb sel" data-lay="classic"><img src="/download/card-preview?job=' + jq + '&amp;session_id=' + sq + '&amp;layout=classic" onerror="this.onerror=null;this.src=\'/static/card-previews/classic.png\'" alt="Classic layout"><span>Classic</span></button>'
                '<button type="button" class="cdthumb" data-lay="bleed"><img src="/download/card-preview?job=' + jq + '&amp;session_id=' + sq + '&amp;layout=bleed" onerror="this.onerror=null;this.src=\'/static/card-previews/bleed.png\'" alt="Full-portrait layout"><span>Full portrait</span></button>'
                '<button type="button" class="cdthumb" data-lay="elegant"><img src="/download/card-preview?job=' + jq + '&amp;session_id=' + sq + '&amp;layout=elegant" onerror="this.onerror=null;this.src=\'/static/card-previews/elegant.png\'" alt="Elegant layout"><span>Elegant</span></button>'
                '</div>'
                '<div class="cdlab">Verse (on the back)</div>'
                '<select id="cdVerse" class="cdsel">'
                '<option value="words">Tribute &mdash; made from their words</option>'
                '<option value="psalm23">Psalm 23</option>'
                '<option value="light">Helen Keller</option>'
                '<option value="custom">Write your own&hellip;</option>'
                '<option value="none">No verse</option>'
                '</select>'
                '<p class="cdvtext" id="cdVtext"></p>'
                '<textarea id="cdCustom" class="cdta" maxlength="240" rows="3" placeholder="Write a short verse or memory&hellip;" style="display:none"></textarea>'
                '<div class="cdhint" id="cdHint" style="display:none">Keep it short &mdash; a line or two reads best (up to 240 characters).</div>'
                '<button class="btn" id="cdDl">Download memorial card (PDF)</button>'
                '<a class="cdlink" href="/static/how-to-print.pdf" target="_blank" rel="noopener">How to print your card &mdash; a quick guide (PDF)</a>'
                '<p class="note" id="cdNote" style="display:none;color:#c0392b"></p>'
            )
            card_js = (
                'var cdLay="classic";'
                'var VT={words:"Their portrait was made from the words of everyone who loved them \\u2014 so their story stays close, always.",'
                'psalm23:"The Lord is my shepherd; I shall not want. He maketh me to lie down in green pastures.",'
                'light:"What we have once enjoyed we can never lose; all that we love deeply becomes a part of us.",custom:"",none:""};'
                'var thumbs=document.getElementById("cdThumbs");'
                'if(thumbs){thumbs.querySelectorAll(".cdthumb").forEach(function(b){b.onclick=function(){'
                'thumbs.querySelectorAll(".cdthumb").forEach(function(x){x.classList.remove("sel");});'
                'b.classList.add("sel");cdLay=b.getAttribute("data-lay");};});}'
                'var vsel=document.getElementById("cdVerse"),vtxt=document.getElementById("cdVtext"),cta=document.getElementById("cdCustom");'
                'var hint=document.getElementById("cdHint");'
                'function vupd(){var v=vsel.value;if(v==="custom"){cta.style.display="block";if(hint)hint.style.display="block";vtxt.style.display="none";}'
                'else{cta.style.display="none";if(hint)hint.style.display="none";vtxt.textContent=VT[v]||"";vtxt.style.display=VT[v]?"block":"none";}}'
                'if(vsel){vsel.onchange=vupd;vupd();}'
                'var cdDl=document.getElementById("cdDl");'
                'if(cdDl){cdDl.onclick=function(){'
                'var nm=(document.getElementById("cdName").value||"").trim();'
                'var dt=(document.getElementById("cdDates").value||"").trim();'
                'var vs=vsel.value,cv=(cta.value||"").trim();'
                'var note=document.getElementById("cdNote");note.style.display="none";'
                'var ot=cdDl.innerHTML;cdDl.disabled=true;cdDl.innerHTML=\'<span class="spin"></span>Making the card\\u2026\';'
                'var q="/download/card?job="+encodeURIComponent(job)+"&session_id="+encodeURIComponent(sid)'
                '+"&name="+encodeURIComponent(nm)+"&dates="+encodeURIComponent(dt)+"&layout="+cdLay+"&verse="+vs'
                '+"&custom_verse="+encodeURIComponent(cv);'
                'fetch(q).then(function(r){if(!r.ok)throw 0;return r.blob();}).then(function(b){'
                'var a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="memorial-card.pdf";'
                'document.body.appendChild(a);a.click();a.remove();cdDl.disabled=false;cdDl.innerHTML=ot;'
                '}).catch(function(){cdDl.disabled=false;cdDl.innerHTML=ot;'
                'note.style.display="block";note.textContent="Couldn\\u2019t make the card \\u2014 please try again.";});};}'
            )
        # Fetch the high-res file in the background (it's composed on first
        # request and can take a few seconds), showing a spinner, then hand the
        # user a ready, instant download instead of a hung button.
        inner = (
            '<div class="check">&#10003;</div>'
            '<h1>' + dl_h1 + '</h1>'
            '<p class="sub" id="sub">Preparing your high-resolution file — this can take up to a minute…</p>'
            '<button class="btn" id="dl" disabled><span class="spin"></span>Preparing…</button>'
            '<button class="btn ghost" id="sh">Share</button>'
            '<p class="note">' + dl_note + '</p>'
            # ---- Phase B: optional reel / tribute-video card (brand-aware) ----
            '<div class="divider"></div>'
            '<h2 class="reel-h">' + reel_title + '</h2>'
            '<p class="sub reel-sub">' + reel_sub + '</p>'
            '<label class="chk"><input type="checkbox" id="cp"> '
            '<span>' + personal_label + '</span></label>'
            + ct_html +
            '<button class="btn" id="mk" disabled>' + reel_btn + '</button>'
            '<div class="link-wrap"><a class="link" href="' + studio_href + '">' + studio_label + '</a></div>'
            '<div id="rlOut" style="display:none">'
            '<p class="sub" id="rlSub">' + ready_label + '</p>'
            '<a class="btn" id="rlMp4" download="typortrait-reel.mp4" style="display:none">Download MP4</a>'
            '<a class="btn ghost" id="rlGif" download="typortrait-reel.gif">Download GIF</a>'
            '<button class="btn ghost" id="rlSh" style="display:none">' + share_label + '</button>'
            + _caption_box_html(_reel_caption(_ref)) +
            '</div>' + card_html +
            '<script>(function(){var url=' + _json.dumps(dl_url) + ';'
            'var job=' + _json.dumps(job) + ',sid=' + _json.dumps(session_id) + ',o=location.origin;'
            'var shareUrl=o+"/p/"+job,prevUrl=o+"/outputs/"+job+"_preview.png";'
            'var btn=document.getElementById("dl"),sub=document.getElementById("sub"),sh=document.getElementById("sh");'
            + _CAPTION_COPY_JS +
            'function save(b){var a=document.createElement("a");a.href=URL.createObjectURL(b);'
            'a.download=' + _json.dumps(dl_fname) + ';document.body.appendChild(a);a.click();a.remove();}'
            # Poll until the background compose has the file on disk, THEN fetch it (an instant
            # cache hit). Polling stops after ~6 min and falls back to the direct fetch, which
            # composes inline as before -- so a warm that never started still delivers.
            'var stUrl="/download/status?job="+encodeURIComponent(job),polls=0;'
            'function grab(){fetch(url).then(function(r){if(!r.ok)throw 0;return r.blob();}).then(function(b){'
            'btn.disabled=false;btn.innerHTML=' + _json.dumps(dl_btn) + ';btn.onclick=function(){save(b);};'
            'sub.textContent="Done! Tap below to save it.";}).catch(function(){'
            'btn.disabled=false;btn.innerHTML=' + _json.dumps(dl_btn) + ';btn.onclick=function(){location.href=url;};'
            'sub.textContent="Tap the button to download your file.";});}'
            'function poll(){polls++;fetch(stUrl).then(function(r){return r.json();}).then(function(d){'
            'if(d&&d.ready){grab();}else if(polls>=120){grab();}else{'
            'if(polls===10)sub.textContent="Still preparing your high-resolution file — about a minute more…";'
            'setTimeout(poll,3000);}}).catch(function(){if(polls>=120){grab();}else{setTimeout(poll,3000);}});}'
            'poll();'
            'sh.onclick=function(){var t=' + _json.dumps(f"Made from the words that describe them — with {_brand_name}.") + ';'
            'var mob=(window.matchMedia&&matchMedia("(pointer:coarse)").matches)||/Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent||"");'
            '(mob&&navigator.canShare?fetch(prevUrl).then(function(r){return r.blob();}).then(function(bl){'
            'var f=new File([bl],"typortrait.png",{type:"image/png"});'
            'if(navigator.canShare({files:[f]}))return navigator.share({title:' + _json.dumps(_brand_name) + ',text:t,url:shareUrl,files:[f]});'
            'throw 0;}):Promise.reject())'
            '.catch(function(){if(navigator.clipboard){navigator.clipboard.writeText(shareUrl);sh.textContent="Link copied — paste anywhere";}else{prompt("Copy this link:",shareUrl);}});};'
            # ---- Reel maker JS ----
            'var cp=document.getElementById("cp"),ct=document.getElementById("ct"),mk=document.getElementById("mk");'
            'var rlOut=document.getElementById("rlOut"),rlSub=document.getElementById("rlSub");'
            'var rlGif=document.getElementById("rlGif"),rlMp4=document.getElementById("rlMp4"),rlSh=document.getElementById("rlSh");'
            'cp.onchange=function(){mk.disabled=!cp.checked;};'
            'mk.onclick=function(){if(!cp.checked)return;'
            'mk.disabled=true;mk.innerHTML=\'<span class="spin"></span>' + making_label + '\';'
            'var fd=new FormData();fd.append("job",job);fd.append("session_id",sid);'
            'fd.append("personal_consent",cp.checked?"on":"");'
            'fd.append("typortrait_consent",(ct&&ct.checked)?"on":"");'
            'fetch("/reel",{method:"POST",body:fd}).then(function(r){return r.json();}).then(function(j){'
            'if(!j||!j.ok){mk.disabled=false;mk.innerHTML=' + _json.dumps(reel_btn) + ';'
            'rlSub.textContent="Sorry, that didn\\u2019t work: "+((j&&(j.detail||j.error))||"please try again.");'
            'rlOut.style.display="block";return;}'
            'mk.style.display="none";rlOut.style.display="block";'
            'rlSub.textContent=j.typortrait_share?"Your reel is ready. Thanks \\u2014 we\\u2019ll review it before posting on our channels.":' + _json.dumps(ready_label) + ';'
            'rlGif.href=j.gif_url;'
            'if(j.mp4_url){rlMp4.href=j.mp4_url;rlMp4.style.display="inline-block";}'
            'var mob=(window.matchMedia&&matchMedia("(pointer:coarse)").matches)||/Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent||"");'
            'if(mob&&navigator.canShare){rlSh.style.display="inline-block";rlSh.onclick=function(){'
            'var u=j.mp4_url||j.gif_url;var nm=j.mp4_url?"typortrait-reel.mp4":"typortrait-reel.gif";'
            'var mt=j.mp4_url?"video/mp4":"image/gif";'
            'fetch(u).then(function(r){return r.blob();}).then(function(bl){'
            'var f=new File([bl],nm,{type:mt});'
            'if(navigator.canShare({files:[f]}))return navigator.share({title:' + _json.dumps(_brand_name) + ',text:' + _json.dumps(f"Made from our words — with {_brand_name}.") + ',url:shareUrl,files:[f]});'
            'throw 0;}).catch(function(){if(navigator.clipboard){navigator.clipboard.writeText(shareUrl);rlSh.textContent="Link copied";}});};}'
            '}).catch(function(){mk.disabled=false;mk.innerHTML="Make my reel";'
            'rlSub.textContent="Network error \\u2014 please try again.";rlOut.style.display="block";});};'
            + card_js +
            '})();</script>'
        )
    else:
        inner = (
            '<h1>Finishing up&hellip;</h1>'
            '<p class="sub">If your payment just completed, your download will be ready in a moment. '
            'Refresh this page; if it doesn&rsquo;t appear, your card may not have been charged.</p>'
            f'<a class="btn" href="/success?job={html.escape(jq)}&amp;session_id={html.escape(sq)}">Refresh</a>'
            '<a class="link" href="' + studio_href + '">Back to the studio</a>'
        )
    page = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>" + _fav_links(fav_brand) +
        (_tracking_scripts() if show_ads else "") +
        f"<title>{_checkout_brand(fav_brand)['name']} — your download</title><link rel='stylesheet' href='/static/inter.css'><style>"
        ":root{--navy:#0d1b3a;--muted:#6b7280;--line:#ece9e3}"
        "*{box-sizing:border-box}body{margin:0;min-height:100dvh;display:flex;align-items:center;justify-content:center;"
        "background:#faf9f7;color:#16203a;font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;padding:24px}"
        ".card{background:#fff;border:1px solid var(--line);border-radius:20px;box-shadow:0 10px 40px rgba(20,30,60,.10);"
        "max-width:440px;width:100%;padding:34px 28px;text-align:center}"
        ".check{width:54px;height:54px;border-radius:50%;background:#0d1b3a;color:#fff;font-size:28px;line-height:54px;margin:0 auto 14px}"
        "h1{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:var(--navy);font-size:26px;margin:6px 0 8px}"
        ".sub{color:var(--muted);font-size:15px;line-height:1.5;margin:0 0 22px}"
        ".btn{display:inline-block;min-width:240px;border-radius:999px;background:var(--navy);color:#fff;font-size:16px;font-weight:600;"
        "padding:14px 28px;margin:10px auto;text-decoration:none;border:none;cursor:pointer}"
        ".btn.ghost{background:#fff;color:var(--navy);border:1.5px solid var(--navy)}"
        ".note{color:var(--muted);font-size:13px;line-height:1.55;margin:18px 2px 0;text-align:left}"
        ".cdf{display:flex;flex-direction:column;gap:9px;margin:4px 0 2px;text-align:left}"
        ".cdf input,.cdf select{width:100%;border:1px solid var(--line);border-radius:11px;padding:11px 12px;font-size:15px;font-family:inherit;background:#fcfbf9;color:#16203a}"
        ".cdlab{font-size:13px;font-weight:600;color:var(--navy);text-align:left;margin:14px 2px 7px}"
        ".cdthumbs{display:flex;gap:8px}"
        ".cdthumb{flex:1;border:2px solid var(--line);border-radius:12px;background:#fff;padding:6px;cursor:pointer;display:flex;flex-direction:column;align-items:center;gap:5px}"
        ".cdthumb img{width:100%;border-radius:6px;display:block}"
        ".cdthumb span{font-size:11px;color:var(--muted)}"
        ".cdthumb.sel{border-color:var(--navy)}.cdthumb.sel span{color:var(--navy);font-weight:600}"
        ".cdsel{width:100%;border:1px solid var(--line);border-radius:11px;padding:11px 12px;font-size:15px;font-family:inherit;background:#fcfbf9;color:#16203a}"
        ".cdvtext{font-size:13px;line-height:1.5;color:var(--muted);font-style:italic;text-align:left;margin:8px 2px 2px}"
        ".cdta{width:100%;border:1px solid var(--line);border-radius:11px;padding:11px 12px;font-size:15px;font-family:inherit;background:#fcfbf9;color:#16203a;margin-top:8px;resize:vertical}"
        ".cdhint{font-size:12px;color:var(--muted);text-align:left;margin:7px 2px 0}"
        ".cdlink{display:inline-block;margin-top:11px;color:var(--navy);font-size:13px;text-decoration:underline}"
        ".link{display:inline-block;margin-top:18px;color:var(--muted);font-size:14px;text-decoration:none}"
        ".btn:disabled{opacity:.75}"
        ".spin{display:inline-block;width:14px;height:14px;margin-right:8px;border-radius:50%;"
        "border:2px solid rgba(255,255,255,.4);border-top-color:#fff;vertical-align:-2px;animation:sp .8s linear infinite}"
        "@keyframes sp{to{transform:rotate(360deg)}}"
        ".divider{height:1px;background:var(--line);margin:24px -4px 18px}"
        ".reel-h{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:var(--navy);font-size:20px;margin:4px 0 6px}"
        ".reel-sub{margin-bottom:14px}"
        ".chk{display:flex;align-items:flex-start;gap:10px;text-align:left;color:#16203a;font-size:13.5px;line-height:1.45;margin:8px 4px}"
        ".chk input{margin-top:3px;flex-shrink:0}"
        ".chk a{color:var(--navy)}"
        ".link-wrap{text-align:center;margin-top:14px}"
        "</style></head><body><div class='card'>" + inner + "</div>" +
        (f"<script>window.addEventListener('load',function(){{"
         f"if(window.trackPurchase)trackPurchase({products.price_for(products.get('digital'), False)[0] / 100:.2f},"
         f"'{CURRENCY.upper()}','digital',{json.dumps(session_id)});}});</script>" if show_ads else "") +
        "</body></html>"
    )
    return HTMLResponse(page)


@app.get("/p/{job}", response_class=HTMLResponse)
def share_page(job: str):
    """Public per-portrait page so a pasted/shared link unfurls with the portrait
    (og:image) and offers a 'make your own' CTA."""
    import html, re as _re
    job = _re.sub(r"[^a-zA-Z0-9]", "", job)[:40]
    # Brand the share page from the recipe: the "Make your own" CTA points at THIS brand's own site
    # (PUBLIC_BASE_URL = the domain this container serves), never a hard-coded typortrait.com.
    try:
        brand_id = str(json.loads((PRIVATE_DIR / f"{job}.json").read_text(encoding="utf-8")).get("brand") or "")
    except Exception:  # noqa: BLE001
        brand_id = ""
    _b = _checkout_brand(brand_id)
    brand_name = _b["name"]
    # "Make your own" -> the BRAND's own marketing site (from the recipe brand), so a pet portrait
    # shared from a container that also serves typortrait still sends people to pawsinwords.com. Falls
    # back to this container's public URL for the generic brand. (og:image stays on PUBLIC_BASE_URL --
    # that's where the preview file actually lives.)
    home = _b.get("home") or PUBLIC_BASE_URL
    prev = OUTPUTS_DIR / f"{job}_preview.png"
    img = (f"{PUBLIC_BASE_URL}/outputs/{job}_preview.png" if prev.exists()
           else f"{PUBLIC_BASE_URL}/og.png")
    title = f"Made from the words that describe them — {brand_name}"
    desc = f"A portrait made entirely of words. Create your own with {brand_name}."
    page = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>" + _fav_links() +
        f"<title>{html.escape(title)}</title>"
        f"<meta property='og:type' content='website'>"
        f"<meta property='og:title' content=\"{html.escape(title)}\">"
        f"<meta property='og:description' content=\"{html.escape(desc)}\">"
        f"<meta property='og:image' content=\"{html.escape(img)}\">"
        "<meta property='og:image:width' content='1200'>"
        "<meta property='og:image:height' content='1500'>"
        "<meta name='twitter:card' content='summary_large_image'>"
        f"<meta name='twitter:title' content=\"{html.escape(title)}\">"
        f"<meta name='twitter:description' content=\"{html.escape(desc)}\">"
        f"<meta name='twitter:image' content=\"{html.escape(img)}\">"
        "<link rel='stylesheet' href='/static/inter.css'><style>*{box-sizing:border-box}body{margin:0;min-height:100dvh;display:flex;align-items:center;"
        "justify-content:center;background:#0a0a0c;color:#f5f3ec;font-family:Inter,-apple-system,BlinkMacSystemFont,"
        "'Segoe UI',Roboto,Helvetica,Arial,sans-serif;padding:24px;text-align:center}"
        ".w{max-width:520px;width:100%}img{width:100%;border-radius:14px;box-shadow:0 16px 50px rgba(0,0,0,.5)}"
        "h1{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;font-size:24px;margin:22px 0 6px}"
        "p{color:#b9b6ae;font-size:15px;margin:0 0 20px}"
        "a{display:inline-block;background:#f5f3ec;color:#0a0a0c;font-weight:700;text-decoration:none;"
        "padding:14px 28px;border-radius:999px;font-size:16px}</style></head><body><div class='w'>"
        f"<img src=\"{html.escape(img)}\" alt=\"A {html.escape(brand_name)} portrait\"/>"
        "<h1>Made from the words that describe them.</h1>"
        "<p>A portrait composed entirely of the words that matter.</p>"
        f"<a href=\"{html.escape(home)}\">Make your own &rarr;</a>"
        "</div></body></html>"
    )
    return HTMLResponse(page)


@app.post("/save-link")
async def save_link(email: str = Form(...), job: str = Form(...)) -> JSONResponse:
    """Exit-intent capture: email a user their private /p/{job} link so they can
    return to a portrait they previewed but didn't buy, before the ~RETENTION_DAYS
    auto-delete. Stores the email as an owned remarketing contact (sidecar) and
    sends the link via the existing SMTP path."""
    import re as _re
    job = _re.sub(r"[^a-zA-Z0-9]", "", job or "")[:40]
    email = (email or "").strip()[:200]
    # The portrait must actually exist (preview composed) for the link to work.
    if not job or not (OUTPUTS_DIR / f"{job}_preview.png").exists():
        return JSONResponse({"ok": False, "error": "unknown_job"}, status_code=404)
    if not _re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return JSONResponse({"ok": False, "error": "bad_email"}, status_code=400)
    sent = admin_mod.send_save_link_email(job, email, _site_brand(_recipe_brand(job))["name"])
    admin_mod.record_save_capture(job, email, emailed=sent)
    return JSONResponse({"ok": True, "emailed": sent})


def _resume_expired_page(b: Optional[dict] = None) -> str:
    """Shown when a saved link is opened after the portrait's files were purged
    by the retention sweep (~RETENTION_DAYS) or the job never existed."""
    b = b or {"name": "Typortrait", "home": "https://typortrait.com", "fav": "typortrait"}
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>" + _fav_links(b["fav"]) +
        f"<title>Portrait expired — {b['name']}</title><link rel='stylesheet' href='/static/inter.css'><style>"
        "*{box-sizing:border-box}body{margin:0;min-height:100dvh;display:flex;align-items:center;"
        "justify-content:center;background:#faf9f7;color:#16203a;font-family:Inter,-apple-system,BlinkMacSystemFont,"
        "'Segoe UI',Roboto,Helvetica,Arial,sans-serif;padding:24px;text-align:center}.w{max-width:440px}"
        ".brand{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;font-size:26px;color:#0d1b3a;font-weight:700;margin:0 0 26px}"
        "h1{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#0d1b3a;font-size:24px;margin:0 0 8px}"
        "p{color:#6b7280;font-size:15px;line-height:1.6;margin:0 0 22px}"
        "a{display:inline-block;background:#0d1b3a;color:#fff;font-weight:700;text-decoration:none;"
        "padding:14px 28px;border-radius:999px;font-size:16px}</style></head><body><div class='w'>"
        f"<div class='brand'>{b['name']}</div>"
        "<h1>This portrait has expired.</h1>"
        f"<p>To keep storage private, we automatically delete uploaded photos and generated files "
        f"after about {RETENTION_DAYS} days, so this saved link is no longer available. "
        "It only takes a minute to make a new one.</p>"
        f"<a href='{b['home']}'>Make a new portrait &rarr;</a>"
        "</div></body></html>"
    )


_RESUME_TPL = """<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
__FAV__
<title>Your saved portrait — __BRANDNAME__</title>
<meta name='robots' content='noindex'>
<link rel="stylesheet" href="/static/inter.css">
<style>
:root{--navy:#0d1b3a;--ink:#16203a;--paper:#faf9f7;--card:#fff;--muted:#6b7280;--line:#ece9e3;
--serif:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;--sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:560px;margin:0 auto;padding:28px 20px 64px}
.brand{font-family:var(--serif);font-size:26px;color:var(--navy);font-weight:700;text-align:center}
.sub{color:var(--muted);font-size:14px;text-align:center;margin:6px 0 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;box-shadow:0 10px 30px rgba(13,27,58,.06);padding:18px;margin-top:22px}
.shot{width:100%;border-radius:12px;display:block}
.wm{color:var(--muted);font-size:12px;text-align:center;margin:10px 0 0}
.t-lbl{font-weight:700;color:var(--navy);font-size:14px}
.t-sub{color:var(--muted);font-size:12.5px;margin:2px 0 10px}
.prod{display:flex;width:100%;text-align:left;gap:10px;align-items:center;justify-content:space-between;border:1.5px solid var(--line);background:#fff;border-radius:14px;padding:12px 14px;margin-top:8px;cursor:pointer;font-family:var(--sans)}
.prod.on{border-color:var(--navy);box-shadow:0 0 0 1px var(--navy) inset}
.pname{font-weight:700;color:var(--ink);font-size:14.5px}
.ptag{display:inline-block;background:#f1e7d2;color:#6b5a2a;font-size:10.5px;font-weight:700;border-radius:999px;padding:2px 8px;margin-left:6px;vertical-align:middle}
.pblurb{color:var(--muted);font-size:12.5px;margin-top:2px}
.pinc{color:var(--navy);font-size:11.5px;font-weight:600;margin-top:5px}
.pprice{color:var(--navy);font-weight:700;font-size:15px;white-space:nowrap;text-align:right}
.pship{color:var(--muted);font-size:11px;font-weight:500}
.sizeRow{display:none;align-items:center;gap:10px;margin-top:12px}
.sizeRow select{flex:1;border:1.5px solid var(--line);border-radius:10px;padding:10px;font-size:15px;font-family:var(--sans)}
.btn{display:block;width:100%;text-align:center;background:var(--navy);color:#fff;border:none;border-radius:999px;padding:15px;font-size:16px;font-weight:700;font-family:var(--sans);cursor:pointer;margin-top:16px}
.btn:disabled{opacity:.6;cursor:default}
.note{color:var(--muted);font-size:12.5px;text-align:center;margin-top:10px;min-height:1em}
.alt{display:block;text-align:center;color:var(--muted);font-size:13px;margin-top:16px;text-decoration:none}
.alt:hover{color:var(--navy)}
</style></head><body><div class="wrap">
<div class="brand">__BRANDNAME__</div>
<div class="sub">Welcome back &mdash; here&rsquo;s the portrait you saved.</div>
<div class="card">
<img class="shot" src="__IMG__" alt="Your saved portrait"/>
<p class="wm">Preview is watermarked &middot; your download and prints are clean, full-resolution.</p>
</div>
<div class="card" id="shop">
<div class="t-lbl" id="shopLbl" style="text-align:center;margin-bottom:12px">Choose your keepsake</div>
<div class="t-sub" id="shopSub">Every keepsake comes with the high-res digital file &mdash; plus phone &amp; desktop wallpapers &mdash; free to keep, reprint, and share.</div>
<div id="productList"></div>
<div class="sizeRow" id="sizeRow"><label for="sizeSel" class="t-lbl">Size</label><select id="sizeSel"></select></div>
<button class="btn" id="buy">Download</button>
<p class="note" id="note"></p>
</div>
<a class="alt" href="__HOME__">Start a new portrait &rarr;</a>
</div>
<script>
const JOB="__JOB__";
let CAT=[], sku="digital", size=null, busy=false;
const buy=document.getElementById("buy"), note=document.getElementById("note"),
      list=document.getElementById("productList"), sizeRow=document.getElementById("sizeRow"),
      sizeSel=document.getElementById("sizeSel");
function money(c){ return "$"+(c/100).toFixed(2); }
function label(){ const p=CAT.find(x=>x.sku===sku); if(!p) return "Download"; return (p.physical?"Order — ":"Download — ")+money(p.price_cents); }
function pick(s){
  const p=CAT.find(x=>x.sku===s)||CAT.find(x=>x.sku==="digital"); if(!p) return;
  sku=p.sku;
  if(p.sizes && p.sizes.length){
    sizeSel.innerHTML=p.sizes.map(x=>"<option>"+x+"</option>").join("");
    if(p.sizes.indexOf(size)<0) size=p.sizes[0];
    sizeSel.value=size; sizeRow.style.display="flex";
  } else { size=null; sizeRow.style.display="none"; }
  document.querySelectorAll(".prod").forEach(el=>el.classList.toggle("on",el.dataset.sku===sku));
  buy.textContent=label();
}
sizeSel.addEventListener("change",e=>{ size=e.target.value; });
function render(data){
  CAT=(data.products||[]).map(p=>Object.assign({},p));
  if(!data.fulfillment_configured){
    document.getElementById("shopLbl").style.display="none";
    document.getElementById("shopSub").style.display="none";
    const d=CAT.find(x=>x.sku==="digital");
    if(d){ sku="digital"; buy.textContent="Download — "+money(d.price_cents); }
    return;
  }
  document.getElementById("shopLbl").style.display="";
  document.getElementById("shopSub").style.display="";
  const order=CAT.slice().sort((a,b)=>(a.physical?1:0)-(b.physical?1:0));
  list.innerHTML="";
  order.forEach(p=>{
    const el=document.createElement("button");
    el.type="button"; el.className="prod"+(p.sku===sku?" on":""); el.dataset.sku=p.sku;
    const tag=p.tag?'<span class="ptag">'+p.tag+'</span>':"";
    const ship=p.shipping_cents>0?'<div class="pship">+'+money(p.shipping_cents)+' ship</div>':"";
    const inc=p.physical?'<div class="pinc">&#10003; High-res digital file included, free</div>':"";
    el.innerHTML='<div><div class="pname">'+p.name+tag+'</div><div class="pblurb">'+p.blurb+'</div>'+inc+'</div>'+
      '<div class="pprice">'+money(p.price_cents)+ship+'</div>';
    el.addEventListener("click",()=>pick(p.sku));
    list.appendChild(el);
  });
  pick("digital");
}
fetch("/products").then(r=>r.json()).then(render).catch(()=>{ note.textContent="Couldn’t load options — refresh to try again."; });
buy.addEventListener("click", async ()=>{
  if(busy) return; busy=true; const old=buy.textContent;
  buy.disabled=true; buy.textContent="Opening secure checkout…"; note.textContent="";
  try{
    const fd=new FormData(); fd.append("job",JOB); fd.append("fmt","png");
    fd.append("sku",sku||"digital"); if(size) fd.append("size",size);
    const r=await fetch("/checkout",{method:"POST",body:fd}); const d=await r.json();
    if(d.ok && d.url){ location.href=d.url; return; }
    note.textContent=({payments_unconfigured:"Checkout isn’t set up yet.",fulfillment_unconfigured:"Print orders aren’t available right now — try the digital download.",missing_or_invalid_size:"Please pick a size first.",unknown_job:"This portrait has expired — start a new one."})[d.error]||"Couldn’t start checkout — please try again.";
  }catch(e){ note.textContent="Network error — please try again."; }
  busy=false; buy.disabled=false; buy.textContent=old;
});
</script></body></html>"""


@app.get("/resume/{job}", response_class=HTMLResponse)
def resume_page(request: Request, job: str):
    """Reopen a saved portrait with working Download + print options, wired to
    the same /checkout contract as the studio. This is the target of the
    exit-intent 'save your portrait' email link, so a returning user can buy the
    exact portrait they previewed — without re-uploading or re-rendering. The
    job's recipe + preview persist until the retention sweep; past that we show a
    friendly expiry page."""
    import re as _re
    job = _re.sub(r"[^a-zA-Z0-9]", "", job or "")[:40]
    recipe = PRIVATE_DIR / f"{job}.json"
    preview = OUTPUTS_DIR / f"{job}_preview.png"
    _b = _site_brand(_recipe_brand(job), request.headers.get("host", ""))
    if not job or not recipe.exists() or not preview.exists():
        return HTMLResponse(_resume_expired_page(_b), status_code=404)
    page = (_RESUME_TPL.replace("__FAV__", _fav_links(_b["fav"]))
            .replace("__BRANDNAME__", _b["name"]).replace("__HOME__", _b["home"])
            .replace("__JOB__", job).replace("__IMG__", f"/outputs/{job}_preview.png"))
    return HTMLResponse(page)


_POLICY_CONTACT = "support@typortrait.com"
# Bump this whenever the policy/legal copy materially changes — it is the audit-trail
# date shown as "Last updated …" on every policy page (Terms/Privacy/Refunds/etc.).
_POLICY_UPDATED = "July 2026"


def _policy_page(title: str, blocks, b: Optional[dict] = None) -> HTMLResponse:
    """Render a policy/legal page. Brand-aware: on a sub-brand host (Faith in Words,
    Loved in Words) the visible name, support email, favicon and back-link follow that
    brand, the customer-facing copy is rebranded, and an operator-disclosure note names
    Typortrait as the responsible legal entity. On typortrait.com the output is
    byte-for-byte identical to before (the default brand is Typortrait)."""
    b = b or {"name": "Typortrait", "home": "/static/index.html",
              "fav": "typortrait", "support": _POLICY_CONTACT}
    bn = b.get("name") or "Typortrait"
    sup = b.get("support") or _POLICY_CONTACT
    body = "".join((f"<h2>{h}</h2>{p}" if h else p) for h, p in blocks)
    back_href, back_lbl, note = "https://typortrait.com/", "Back to Typortrait&trade;", ""
    if bn != "Typortrait":
        # Full rebrand of customer-facing copy; the LEGAL entity stays Typortrait, so
        # controller/liability/indemnity clauses still name the real operating company.
        body = (body.replace("(which also operates the <b>Loved in Words</b> memorial service) ", "")
                    .replace(_POLICY_CONTACT, sup)
                    .replace("Typortrait&trade;", bn)
                    .replace("Typortrait", bn))
        back_href, back_lbl = (b.get("home") or "/static/index.html"), f"Back to {bn}"
        note = (f"<p class='note'>{bn} is a brand operated by <b>Typortrait</b>. In this policy, "
                f"&ldquo;{bn}&rdquo; and &ldquo;we&rdquo; refer to that service; the entity legally "
                f"responsible for it is Typortrait. For any request under this policy, contact "
                f"<a href='mailto:{sup}'>{sup}</a>.</p>")
    page = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>" + _fav_links(b.get("fav") or "typortrait") +
        f"<title>{title} — {bn}</title><link rel='stylesheet' href='/static/inter.css'><style>"
        "body{margin:0;background:#faf9f7;color:#16203a;font-family:Inter,-apple-system,BlinkMacSystemFont,"
        "'Segoe UI',Roboto,Helvetica,Arial,sans-serif;line-height:1.6}"
        ".wrap{max-width:760px;margin:0 auto;padding:40px 22px 80px}"
        "h1{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#0d1b3a;font-size:30px;margin:0 0 4px}"
        "h2{font-size:18px;color:#0d1b3a;margin:28px 0 6px}.upd{color:#6b7280;font-size:14px;margin:0 0 8px}"
        "p,li{font-size:15px;color:#2b3550}ul{margin:6px 0 0;padding-left:20px}"
        "a{color:#0d1b3a}.back{display:inline-block;margin-bottom:18px;color:#6b7280;text-decoration:none;font-size:14px}"
        ".note{background:#fff;border:1px solid #ece9e3;border-left:4px solid #c9a24a;border-radius:10px;padding:12px 14px;font-size:13px;color:#6b5a2a}"
        "</style></head><body><div class='wrap'>"
        f"<a class='back' href='{back_href}'>&larr; {back_lbl}</a>"
        f"<h1>{title}</h1><p class='upd'>Last updated {_POLICY_UPDATED}</p>"
        + note + body +
        f"<h2>Contact</h2><p>Questions? Email <a href='mailto:{sup}'>{sup}</a>.</p>"
        "</div></body></html>"
    )
    return HTMLResponse(page)


@app.get("/terms", response_class=HTMLResponse)
def terms(request: Request):
    b = _trust_brand(request.headers.get("host", ""))
    if b["kind"] == "faith":
        # FaithInWords is a PRE-MADE storefront: no photo upload, no biometric
        # processing. Use storefront-accurate Terms instead of the studio's upload copy.
        blocks = [
            ("1. Acceptance", "<p>By using Typortrait (the &ldquo;Service&rdquo;) you agree to these Terms of Use. If you do not agree, please do not use the Service.</p>"),
            ("2. What we sell", "<p>Typortrait sells <b>ready-made</b> digital word-portrait artwork and fine-art prints. Each portrait is a finished piece composed entirely of words. You purchase and download the artwork, or order it as a print. There is <b>no photo upload</b> &mdash; nothing is created from images you provide.</p>"),
            ("3. Your license", "<p>Your purchase grants you a license to use the artwork for <b>personal, non-commercial</b> purposes: display it, print it for yourself, and use any included wallpapers on your own devices. You may not resell, redistribute, or use the artwork commercially without our written permission.</p>"),
            ("4. Intellectual property", "<p>All artwork, designs, imagery and text on the Service are owned by Typortrait and protected by copyright. Your purchase grants the license above; it does not transfer ownership of the underlying work.</p>"),
            ("5. Orders &amp; payment", "<p>Prices are shown at checkout and processed securely by Stripe; we never see or store your full card details. Digital files are delivered immediately: by purchasing you agree to that immediate delivery and, where applicable, acknowledge that you waive your 14-day right of withdrawal once the download begins.</p>"),
            ("6. Prints &amp; shipping", "<p>Physical prints and framed pieces are produced to order by our print-on-demand partner and shipped directly to you. Delivery times are estimates and depend on the carrier. Title and risk pass to you on delivery.</p>"),
            ("7. Returns", "<p>If anything is wrong &mdash; a download problem, or a print that arrives damaged, defective or not as ordered &mdash; <b>we&rsquo;ll fix it or refund it.</b> See our <a href=\"/refunds\">Refund Policy</a>, which forms part of these Terms.</p>"),
            ("8. Acceptable use", "<p>Do not resell or redistribute the artwork or the Service, attempt to disrupt it, or use it for any unlawful purpose.</p>"),
            ("9. Disclaimer &amp; limitation of liability", "<p>The Service and artwork are provided &ldquo;as is&rdquo; without warranties of any kind. To the maximum extent permitted by law, Typortrait&rsquo;s total liability for any claim relating to an order will not exceed the amount you paid for that order. Nothing in these Terms limits rights you have under applicable consumer-protection law.</p>"),
            ("10. Changes &amp; governing law", "<p>We may update these Terms; continued use means you accept the changes, and the current version is always posted here. These Terms are governed by the laws of New York State, United States of America.</p>"),
        ]
        return _policy_page("Terms of Use", blocks, b)
    blocks = [
        ("1. Acceptance", "<p>By using Typortrait (the &ldquo;Service&rdquo;) you agree to these Terms of Use. If you do not agree, please do not use the Service. You must be at least 13 years old to use the Service, and if you are under 18 you must have your parent or legal guardian&rsquo;s permission. The Service is not for children under 13.</p>"),
        ("2. The Service", "<p>Typortrait turns a photo and words you provide into a typographic portrait, offered as a free watermarked preview and a paid, watermark-free digital download.</p>"),
        ("3. Your content and rights", "<p>For any image you upload, you confirm that:</p><ul>"
            "<li>you own it or have all rights and permissions necessary to use it;</li>"
            "<li>it does not depict copyrighted characters, brand logos, or celebrities/public figures without authorization;</li>"
            "<li>it contains no explicit, unlawful, hateful, defamatory, or infringing material;</li>"
            "<li>it does not depict a minor without the consent of their parent or guardian.</li></ul>"
            "<p>You are solely responsible for the images and words you submit. You grant Typortrait a limited license to process your image and text only to create and deliver your portrait.</p>"),
        ("4. Prohibited uses", "<p>Do not use the Service for unlawful, infringing, deceptive, or harmful purposes; do not upload other people&rsquo;s images without permission; do not resell or redistribute the Service itself.</p>"),
        ("5. Purchases and refunds", "<p>Prices are shown at checkout and processed securely by Stripe. The preview is free and watermarked; payment unlocks a watermark-free, high-resolution download for your personal and gift use. Digital files are delivered immediately: by purchasing you agree to that immediate delivery and, where applicable, acknowledge that you waive your 14-day right of withdrawal once the download begins. Personalized prints are made to order. If anything is wrong &mdash; a quality issue with your file, or a print that arrives damaged or not as ordered &mdash; <b>we&rsquo;ll fix it or refund it</b>. See our <a href=\"/refunds\">Refund Policy</a> for the details.</p>"),
        ("6. Intellectual property", "<p>You receive a license to use your generated portrait for personal, non-commercial purposes, including printing and gifting. Typortrait retains all rights in the Service, software, and brand.</p>"),
        ("6.5 Optional social-sharing license", "<p>After purchase you may, at your option, generate a short shareable &ldquo;reel&rdquo; version of your portrait. At that step you will see two checkboxes:</p><ul>"
            "<li><b>Personal use</b> &mdash; confirms that you will share the reel yourself. This does not transfer any rights to Typortrait.</li>"
            "<li><b>Allow Typortrait to feature this on our social channels</b> &mdash; this box is <b>off by default</b>. If you tick it, you grant Typortrait a revocable, non-exclusive, worldwide, royalty-free license to use the resulting reel (which includes your portrait, the words you provided, and the photo as used inside the reel) for promotional posts on Typortrait&rsquo;s own websites and social channels.</li></ul>"
            "<p>You can revoke the optional license at any time by emailing us, and we will remove the post within a reasonable period. Generating the reel is always optional; nothing is shared on our channels unless you explicitly tick the second box.</p>"),
        ("7. Disclaimer", "<p>The Service is provided &ldquo;as is&rdquo; without warranties of any kind. Results depend on the photo you provide.</p>"),
        ("8. Limitation of liability", "<p>To the maximum extent permitted by law, Typortrait is not liable for indirect or consequential damages, and total liability will not exceed the amount you paid.</p>"),
        ("9. Indemnification", "<p>You agree to indemnify Typortrait against claims arising from your content or your breach of these Terms.</p>"),
        ("10. Changes and governing law", "<p>We may update these Terms; continued use means you accept the changes. These Terms are governed by the laws of New York State, United States of America.</p>"),
    ]
    return _policy_page("Terms of Use", blocks, b)


@app.get("/refunds", response_class=HTMLResponse)
def refunds(request: Request):
    blocks = [
        ("Our promise", "<p>We want you to love your portrait. If anything is wrong, tell us &mdash; <b>we&rsquo;ll fix it or refund it.</b> Email <a href='mailto:support@typortrait.com'>support@typortrait.com</a>.</p>"),
        ("Digital downloads", "<p>Your watermark-free download is delivered instantly, so purchases are generally final once delivered. But if the file has a quality problem &mdash; a poor likeness, a rendering glitch, or the wrong file &mdash; we will <b>re-create it or refund you in full</b>. Just contact us with your order details.</p>"),
        ("Prints &amp; physical products", "<p>Prints are made to order, so we don&rsquo;t accept &ldquo;changed my mind&rdquo; returns on a personalized item. But if your print arrives <b>damaged, defective, or not as ordered</b>, we&rsquo;ll <b>reprint or refund it</b> &mdash; send us a photo of the issue and we&rsquo;ll make it right.</p>"),
        ("How to request a refund", "<p>Email <a href='mailto:support@typortrait.com'>support@typortrait.com</a> with your order number (and a photo, for print issues). Approved refunds go back to your original payment method via Stripe, usually within a few business days.</p>"),
        ("EU/UK customers", "<p>For digital downloads you agree at checkout to immediate delivery and acknowledge that you lose your 14-day right of withdrawal once the download begins. Personalized prints are likewise exempt from the 14-day withdrawal right. None of this affects your statutory rights regarding faulty goods, which we always honor.</p>"),
    ]
    return _policy_page("Refund Policy", blocks, _trust_brand(request.headers.get("host", "")))


@app.get("/privacy", response_class=HTMLResponse)
def privacy(request: Request):
    b = _trust_brand(request.headers.get("host", ""))
    if b["kind"] == "faith":
        # Pre-made storefront: no photo upload, no facial geometry, no biometric data.
        blocks = [
            ("Overview", "<p>This Privacy Policy explains what Typortrait (&ldquo;we&rdquo;) collects, why, and your rights. Every portrait we sell is <b>pre-made</b> &mdash; we do <b>not</b> ask for or process any photo, and there is no facial-geometry or biometric processing. We collect only what we need to deliver your order.</p>"),
            ("Who we are", f"<p>Typortrait is the organization responsible for, and the data controller of, the information described here. Contact us at <a href='mailto:{_POLICY_CONTACT}'>{_POLICY_CONTACT}</a> with any privacy question, to exercise your rights, or to raise a concern.</p>"),
            ("What we collect", "<ul>"
                "<li><b>Order and contact details</b> &mdash; your email, and (for prints) the shipping name and address you provide.</li>"
                "<li><b>Payment information</b>, processed by Stripe. We do not see or store your full card details.</li>"
                "<li><b>Basic technical data</b> (e.g., server logs, approximate region) needed to operate and secure the site.</li></ul>"
                "<p>We do <b>not</b> collect photos, images, or biometric data of any kind.</p>"),
            ("How we use it", "<p>Solely to process and deliver your order, provide support, take payment, and operate, secure and improve the site. We do not sell your personal information.</p>"),
            ("Payments", "<p>Payments are handled by <b>Stripe</b>. Your card details go directly to Stripe over an encrypted connection &mdash; we never see or store them.</p>"),
            ("Print fulfillment", "<p>For physical orders we share only what is needed &mdash; your shipping details and the artwork &mdash; with our print-on-demand partner (<b>Printful</b>) so they can produce and ship your item.</p>"),
            ("Retention", "<p>We keep order, payment and transaction records only as long as needed to provide the service and to meet tax, accounting, and other legal obligations, then delete or anonymise them.</p>"),
            ("Sharing and sub-processors", "<p>We share personal data only with the providers needed to run the store:</p><ul>"
                "<li><b>Stripe</b> &mdash; payment processing.</li>"
                "<li><b>Printful</b> &mdash; print-on-demand fulfillment, physical orders only (receives your shipping details).</li>"
                "<li><b>IONOS</b> &mdash; hosting and infrastructure.</li>"
                "<li><b>Umami</b> &mdash; privacy-first, cookieless analytics.</li></ul>"
                "<p>We <b>do not sell or &ldquo;share&rdquo;</b> your personal information (as defined under U.S. state privacy laws), and we do not use it for cross-context behavioral advertising. We may disclose information if required by law.</p>"),
            ("Cookies", "<p>We use only the essential cookies needed for checkout and to keep the site functioning. We do not run third-party advertising trackers.</p>"),
            ("International transfers", "<p>We operate from the United States, so if you are outside the U.S. your information is transferred to and processed there. Where required, we rely on appropriate safeguards (such as the EU Standard Contractual Clauses).</p>"),
            ("Your rights", "<p>Depending on where you live (including under the EU/UK GDPR, California&rsquo;s CCPA/CPRA, and Canada&rsquo;s PIPEDA), you may have rights to access, correct, delete, or port the personal information associated with your order, and to object to or restrict its processing. To exercise them, email <a href='mailto:{c}'>{c}</a>. We will not discriminate against you for exercising your rights.</p>".format(c=_POLICY_CONTACT)),
            ("Security", "<p>We use reasonable technical and organisational measures to protect your data, but no method of transmission or storage is completely secure.</p>"),
            ("Changes", "<p>We may update this policy; the &ldquo;last updated&rdquo; date above will change accordingly.</p>"),
        ]
        return _policy_page("Privacy Policy", blocks, b)
    blocks = [
        ("Overview", "<p>This Privacy Policy explains what Typortrait (&ldquo;we&rdquo;) collects, why, and your rights. We collect only what we need to create your portrait and process your order. For how we handle facial geometry specifically, see our <a href=\"/biometric-policy\">Biometric Data Policy</a>.</p>"),
        ("Who we are", f"<p>Typortrait (which also operates the <b>Loved in Words</b> memorial service) is the organization responsible for, and the data controller of, the information described here. Contact our privacy contact at <a href='mailto:{_POLICY_CONTACT}'>{_POLICY_CONTACT}</a> with any privacy question, to exercise your rights, or to raise a concern.</p>"),
        ("What we collect", "<ul>"
            "<li><b>Images you upload</b> and the <b>words/message</b> you enter.</li>"
            "<li><b>Facial geometry</b> derived from your photo, used transiently to place the type. We do <b>not</b> create or store a faceprint/biometric template &mdash; see the <a href=\"/biometric-policy\">Biometric Data Policy</a>.</li>"
            "<li><b>Payment information</b>, processed by Stripe. We do not see or store your full card details.</li>"
            "<li><b>Order and contact details</b> (e.g., email; shipping address for prints).</li>"
            "<li><b>Basic technical data</b> (e.g., server logs, approximate region) needed to operate and secure the Service.</li></ul>"),
        ("Legal bases (GDPR/UK GDPR)", "<p>Where the UK/EU GDPR applies, we rely on: <b>your explicit consent</b> to analyze facial geometry (a special category of data &mdash; we ask before processing); <b>performance of a contract</b> to create and deliver your portrait and fulfill orders; and our <b>legitimate interests</b> in operating, securing, and improving the Service. You can withdraw consent at any time, which stops further processing.</p>"),
        ("How we use it", "<p>To generate and deliver your portrait, process your payment and any print order, provide support, and operate, secure, and improve the Service. We do <b>not</b> use your photo to train face-recognition systems, and we do not use it to identify anyone.</p>"),
        ("Storage and retention", f"<p>Your uploaded photo and generated files are stored only to provide your preview and download, and are <b>automatically deleted after about {RETENTION_DAYS} days</b>. Facial geometry is computed in memory at render time and discarded immediately &mdash; no faceprint is retained. You can request earlier deletion at any time via our <a href=\"/data-request\">data request page</a>.</p>"
            "<p>We may retain limited order, payment, and transaction records for longer where required for tax, accounting, fraud-prevention, or other legal obligations. We also keep a minimal <b>record of your consent</b> (the fact that you consented and confirmed your age &mdash; no photo or biometric data) for longer, so we can demonstrate that consent was given.</p>"
            "<p>For resilience, we keep encrypted, off-site backups. After you delete your data (or it reaches the deletion period above), a copy may persist in those backups for a short additional period &mdash; about 35 days &mdash; until they rotate and it is purged. Deletions you request take effect in the live Service immediately.</p>"),
        ("Sharing and sub-processors", "<p>We share personal data only with the service providers (sub-processors) needed to run Typortrait:</p><ul><li><b>Stripe</b> &mdash; payment processing (we never see your full card details).</li><li><b>Printful</b> &mdash; print-on-demand fulfillment, physical orders only (receives your shipping details).</li><li><b>IONOS</b> &mdash; hosting and infrastructure (stores your photo and order data on our behalf).</li><li><b>OpenAI</b> &mdash; content moderation of the words you type (never your photo).</li><li><b>Umami</b> &mdash; privacy-first, cookieless analytics.</li><li><b>Backblaze B2</b> &mdash; encrypted, off-site backups of your data (United States), so we can recover the Service after a failure.</li></ul><p>We <b>do not sell or &ldquo;share&rdquo;</b> your personal information (as those terms are defined under U.S. state privacy laws), and we do not use it for cross-context behavioral advertising. We may disclose information if required by law. This list may change as our providers do; the &ldquo;last updated&rdquo; date above reflects the current set.</p>"
            "<p><b>Optional social feature.</b> After purchase you may generate a shareable &ldquo;reel&rdquo;; it appears on our channels only if you explicitly tick the optional box (off by default). See section 6.5 of the <a href=\"/terms\">Terms of Use</a>.</p>"),
        ("International transfers", "<p>We operate from the United States, so if you are outside the U.S. your information is transferred to and processed there. Where required, we rely on appropriate safeguards (such as the EU Standard Contractual Clauses) and/or your consent.</p>"),
        ("Your rights", "<p>Depending on where you live, you may have rights to access, correct, delete, port, or object to/restrict processing of your data, and to withdraw consent. To exercise them, use our <a href=\"/data-request\">data request page</a> or email us. We will not discriminate against you for exercising your rights, and we respond within the time limits the law requires.</p>"),
        ("California (CCPA/CPRA)", "<p>California residents have the rights to know, delete, and correct their personal information, and to limit the use of sensitive personal information. Your photo and facial geometry are treated as <b>sensitive personal information</b>, used only to provide the portrait you requested. We do not sell or share personal information. Submit a request via our <a href=\"/data-request\">data request page</a>.</p>"),
        ("Canada (PIPEDA)", "<p>If you are in Canada, we handle your personal information in accordance with the federal "
            "<b>Personal Information Protection and Electronic Documents Act (PIPEDA)</b> and substantially similar provincial "
            "laws, including <b>Quebec&rsquo;s Law&nbsp;25</b> and the personal-information laws of British Columbia and Alberta. "
            "We collect, use, and disclose personal information only for the purposes described in this policy, and we obtain "
            "your <b>express consent</b> before analyzing the facial geometry in your photo &mdash; sensitive information that "
            "we process transiently and <b>never retain as a faceprint</b>. We do <b>not</b> create or maintain a biometric "
            "database (see our <a href=\"/biometric-policy\">Biometric Data Policy</a>). You may <b>access or correct</b> your "
            "information, <b>withdraw consent</b>, or request its deletion at any time through our "
            "<a href=\"/data-request\">data request page</a>. Because we operate from the United States, your information is "
            "transferred to and processed there and may be subject to access by U.S. authorities under U.S. law; we remain "
            "accountable for it and require our service providers to safeguard it. If you have a concern we cannot resolve, "
            "you may contact the <b>Office of the Privacy Commissioner of Canada</b> &mdash; and, in Quebec, the "
            "<b>Commission d&rsquo;acc&egrave;s &agrave; l&rsquo;information</b>.</p>"),
        ("Photos of other people", "<p>If you upload a photo of someone else, you confirm you have the right to do so (see the <a href=\"/terms\">Terms of Use</a>). If you believe your image was uploaded without your permission, contact us via the <a href=\"/data-request\">data request page</a> and we will remove it.</p>"),
        ("Children", "<p>The Service is not directed to children under 13, and you should not upload a minor&rsquo;s photo without the consent of their parent or guardian.</p>"),
        ("Security", "<p>We use reasonable technical and organisational measures to protect your data, but no method of transmission or storage is completely secure.</p>"),
        ("Changes", "<p>We may update this policy; the &ldquo;last updated&rdquo; date above will change accordingly.</p>"),
    ]
    return _policy_page("Privacy Policy", blocks, b)


@app.get("/biometric-policy", response_class=HTMLResponse)
def biometric_policy(request: Request):
    blocks = [
        ("What this covers", "<p>This Biometric Data Policy explains how Typortrait handles facial geometry, including for the purposes of the Illinois Biometric Information Privacy Act (BIPA) and similar laws. It is our publicly available written policy for biometric data.</p>"),
        ("What we analyze and why", "<p>To turn your photo into a typographic portrait, our software analyzes the geometry of the face in the image (the relative positions of facial features) so it can place the type along the contours of the face. This face-geometry analysis is the only biometric processing we perform, and its sole purpose is to render the artwork you requested.</p>"),
        ("We do not store a faceprint", "<p>The facial geometry is computed in memory at the moment of rendering and then discarded. We do <b>not</b> create, store, or maintain a biometric template or &ldquo;faceprint,&rdquo; and we do <b>not</b> use it to identify you or anyone else, for face recognition, for surveillance, or to train such systems.</p>"),
        ("Consent", "<p>Before we process your photo, we ask you to confirm that you understand this analysis and consent to it, and that you have the right to upload the image. We do not process the face until you give that consent, and you can withdraw it at any time.</p>"),
        ("Retention and destruction", f"<p>Because we keep no biometric template, there is nothing biometric to retain beyond the moment of rendering. The <b>source photo</b> you upload is stored only to provide your preview and download and is automatically deleted after about {RETENTION_DAYS} days, or sooner on request, and purged from our encrypted off-site backups as they rotate (within about 35 days). This is our written retention schedule and destruction guideline for biometric data.</p>"),
        ("No sale or disclosure", "<p>We do not sell, lease, trade, or otherwise profit from biometric data, and we do not disclose it to third parties except as strictly necessary to provide the Service or as required by law.</p>"),
        ("Canada (PIPEDA &amp; Quebec Law&nbsp;25)", "<p>For visitors in Canada, the facial-geometry analysis described here is "
            "performed transiently and immediately discarded: we do <b>not</b> create, store, or maintain a biometric "
            "database. We obtain your <b>express consent</b> before any analysis and honor withdrawal and deletion requests, "
            "consistent with <b>PIPEDA</b> and <b>Quebec&rsquo;s Law&nbsp;25</b>. You can withdraw consent and request deletion "
            "at any time via our <a href=\"/data-request\">data request page</a>.</p>"),
        ("Availability", "<p>To reduce risk, the Service may be unavailable to visitors in certain locations (for example, Illinois). Where it is available, the protections above apply.</p>"),
        ("Your choices", "<p>You can withdraw consent and request deletion of your photo at any time via our <a href=\"/data-request\">data request page</a>. See our <a href=\"/privacy\">Privacy Policy</a> for the full picture.</p>"),
    ]
    return _policy_page("Biometric Data Policy", blocks, _trust_brand(request.headers.get("host", "")))


_JOB_RE = re.compile(r"^[a-f0-9]{12}$")


def _purge_job(job_id: str) -> int:
    """Delete the personal/biometric artifacts for a job (source photo, recipe,
    mask, previews, clean PNGs). The minimal CONSENT RECORD is intentionally KEPT
    (it holds no photo/biometric data) as proof that consent was given -- evidence
    we may need even after a deletion request. Returns the number of files removed."""
    if not _JOB_RE.match((job_id or "").strip().lower()):
        return 0
    jid = job_id.strip().lower()
    removed = 0
    for d, pattern in ((PRIVATE_DIR, f"{jid}.*"), (PRIVATE_DIR, f"{jid}_*"),
                       (OUTPUTS_DIR, f"{jid}_*"), (OUTPUTS_DIR, f"{jid}.*")):
        try:
            for f in d.glob(pattern):
                try:
                    if f.name.endswith(".consent.json") or f.name.endswith(".biometric_consent.json"):
                        continue   # retain consent evidence (no biometric data)
                    if f.is_file():
                        f.unlink()
                        removed += 1
                except OSError:
                    pass
        except OSError:
            pass
    return removed


_DATA_REQUEST_FORM = (
    "<h2>Request access to or deletion of your data</h2>"
    "<p>Use this form to ask us to delete the photo and files for a portrait you created, "
    "or to access, correct, or object to the data we hold. If you have your portrait link, "
    "paste its job ID for an immediate deletion; otherwise leave it blank and we&rsquo;ll "
    "action your request and reply by email.</p>"
    "<form method='post' action='/data-request' class='dr'>"
    "<label>Your email<br><input type='email' name='email' required placeholder='you@example.com'></label>"
    "<label>Request type<br><select name='request_type'>"
    "<option value='delete'>Delete my data</option>"
    "<option value='access'>Access my data</option>"
    "<option value='correct'>Correct my data</option>"
    "<option value='object'>Object to / restrict processing</option>"
    "<option value='takedown'>Remove a photo of me uploaded by someone else</option>"
    "<option value='report_abuse'>Report inappropriate or abusive content</option>"
    "</select></label>"
    "<label>Portrait job ID (optional, 12 characters)<br><input type='text' name='job_id' maxlength='12' placeholder='e.g. a1b2c3d4e5f6'></label>"
    "<label>Details (optional)<br><textarea name='details' rows='3'></textarea></label>"
    "<button type='submit'>Submit request</button>"
    "</form>"
    "<style>form.dr label{display:block;margin:14px 0}form.dr input,form.dr select,form.dr textarea"
    "{width:100%;max-width:420px;padding:8px;border:1px solid #d8d4cc;border-radius:8px;font:inherit;box-sizing:border-box}"
    "form.dr button{margin-top:16px;background:#0d1b3a;color:#fff;border:0;border-radius:8px;padding:10px 18px;font:inherit;cursor:pointer}</style>"
)


@app.get("/data-request", response_class=HTMLResponse)
def data_request_page(request: Request):
    return _policy_page("Data Request", [("", _DATA_REQUEST_FORM)],
                        _trust_brand(request.headers.get("host", "")))


@app.post("/data-request", response_class=HTMLResponse)
async def data_request_submit(
    request: Request,
    email: str = Form(""),
    request_type: str = Form("delete"),
    job_id: str = Form(""),
    details: str = Form(""),
):
    """Self-serve data request. A valid job ID is deleted immediately; every
    request is logged server-side so the operator can fulfill non-job requests
    within the statutory window (see data/data_requests.log)."""
    jid = (job_id or "").strip().lower()
    deleted = _purge_job(jid) if jid else 0
    import time as _t, threading
    rec = {
        "ts": int(_t.time()),
        "email": (email or "").strip()[:200],
        "type": (request_type or "")[:40],
        "job_id": jid[:24],
        "deleted_files": deleted,
        "details": (details or "")[:2000],
        "region": _region_token(request) or None,
    }
    try:
        with (DATA_DIR / "data_requests.log").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001
        pass
    # Notify the admin so the statutory response window isn't missed (best-effort,
    # off-thread; no-op if SMTP isn't configured).
    try:
        threading.Thread(target=admin_mod.send_data_request_email, args=(rec,), daemon=True).start()
    except Exception:  # noqa: BLE001
        pass
    msg = ("Your portrait files were deleted." if deleted
           else "We&rsquo;ve received your request.")
    body = (f"<h2>Thank you</h2><p>{msg} We will action your request and contact you at the email "
            "you provided if anything further is needed. Most requests are completed within 30 days "
            "(sooner where the law requires).</p>"
            "<p><a href='https://typortrait.com/'>&larr; Back to Typortrait</a></p>")
    return _policy_page("Data request received", [("", body)],
                        _trust_brand(request.headers.get("host", "")))


@app.get("/compliance/region")
def compliance_region(request: Request) -> JSONResponse:
    """Lets the studio disable upload up front for blocked regions. The /measure
    and /render gates still enforce this server-side regardless of the client."""
    blocked = _blocked_region(request)
    return JSONResponse({"blocked": bool(blocked),
                         "detail": _GEO_BLOCK_DETAIL if blocked else ""})

@app.post("/webhook/printful")
async def webhook_printful(request: Request) -> JSONResponse:
    """Printful shipment updates. Printful's classic webhooks carry NO signature, so
    this is guarded by a secret in the query string (PRINTFUL_WEBHOOK_SECRET) plus a
    store-id check on the payload. Returns 200 for anything understood or safely
    ignored -- a non-200 makes Printful retry, and a retry storm helps nobody."""
    import os
    secret = (os.environ.get("PRINTFUL_WEBHOOK_SECRET", "") or "").strip()
    if not secret or request.query_params.get("k", "") != secret:
        return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
    try:
        evt = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "bad_json"}, status_code=400)

    want = str(os.environ.get("PRINTFUL_STORE_ID", "") or "").strip()
    got = str(evt.get("store") or "").strip()
    if want and got and got != want:
        return JSONResponse({"ok": True, "ignored": "other_store"})

    etype = str(evt.get("type") or "")
    data = evt.get("data") or {}
    pf_order = data.get("order") or {}
    ext = str(pf_order.get("external_id") or "").strip()
    pf_id = pf_order.get("id")

    row = orders_db.get(ext) if ext else None
    if row is None and pf_id:
        try:
            row = orders_db.get_by_printful_id(int(pf_id))
        except Exception:
            row = None
    if row is None:
        return JSONResponse({"ok": True, "ignored": "unknown_order"})

    oid = row["id"]
    if etype == "package_shipped":
        ship = data.get("shipment") or {}
        trk = ship.get("tracking_url") or ship.get("tracking_number") or None
        orders_db.mark_shipped(order_id=oid, tracking_url=trk, raw=evt)
        try:
            to = (row.get("customer_email") or "").strip()
            if to:
                from .admin import send_email
                link = ('<p><a href="%s">Track your parcel</a></p>' % trk) if (trk or "").startswith("http") else ""
                send_email(to, "Your order has shipped",
                           "<p>Good news &mdash; your order is on its way.</p>" + link,
                           "Good news - your order is on its way." + ((" Tracking: " + trk) if trk else ""))
        except Exception:
            pass
    elif etype in ("order_canceled", "order_failed", "package_returned"):
        orders_db.mark_error(order_id=oid, error_message="printful:" + etype)
    else:
        return JSONResponse({"ok": True, "ignored": etype})
    return JSONResponse({"ok": True, "type": etype, "order": oid})


_SIBLING_LEAD = {
    ("lovedinwords", "pawsinwords"):  "Remembering a pet?",
    ("lovedinwords", "faithinwords"): "Prefer scripture?",
    ("pawsinwords",  "lovedinwords"): "Remembering a person?",
    ("pawsinwords",  "faithinwords"): "Prefer scripture?",
    ("faithinwords", "lovedinwords"): "A memorial portrait?",
    ("faithinwords", "pawsinwords"):  "Remembering a pet?",
}


def _sibling_links(fav: str = "") -> str:
    """Quiet cross-links to the sibling brands. FOOTER ONLY, deliberately: someone
    part-way through making a memorial should never be sold something else. This is
    for the visitor who landed on the wrong site and needs to find the right one."""
    cur = (fav or "").strip().lower()
    order = ["lovedinwords", "faithinwords", "pawsinwords"]
    if cur not in order:
        return ""
    out = []
    for other in order:
        if other == cur:
            continue
        n, h, _f = _SITE_BRANDS[other]
        lead = _SIBLING_LEAD.get((cur, other), "")
        out.append(((lead + " ") if lead else "") + '<a href="' + h + '">' + n + "</a>")
    return '<div class="op">' + " &nbsp;&middot;&nbsp; ".join(out) + "</div>"


def _v(path: str) -> str:
    """Append the file's mtime as ?v= so a re-rendered static image busts the browser
    cache. Without it a replaced JPEG keeps serving the old bytes from every visitor's
    cache indefinitely -- the filename never changes, so nothing tells them to refetch."""
    try:
        from .config import STATIC_DIR as _SD
        rel = path.split("?", 1)[0].replace("/static/", "", 1)
        return "%s?v=%d" % (path, int((_SD / rel).stat().st_mtime))
    except Exception:
        return path
