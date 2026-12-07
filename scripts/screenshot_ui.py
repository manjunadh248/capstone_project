"""Screenshot each dashboard view (for UI review). Usage: python scripts/screenshot_ui.py [out_dir]"""
import sys
from playwright.sync_api import sync_playwright

out = sys.argv[1] if len(sys.argv) > 1 else "outputs"
import os
os.makedirs(out, exist_ok=True)
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto("http://127.0.0.1:8000/#data"); pg.wait_for_timeout(5000)
    pg.screenshot(path=f"{out}/ui_1_data.png")
    pg.click("button.nav[data-v=pros]"); pg.wait_for_timeout(2500)
    pg.click(".tgt >> nth=1"); pg.wait_for_timeout(3000)
    pg.screenshot(path=f"{out}/ui_2_pros.png")
    pg.click("button.nav[data-v=agent]"); pg.wait_for_timeout(800)
    pg.click("#runAgent"); pg.wait_for_timeout(4000)
    pg.screenshot(path=f"{out}/ui_4_agent.png")
    pg.click("button.nav[data-v=res]"); pg.wait_for_selector("#chartVOI .main-svg", timeout=120000); pg.wait_for_timeout(800)
    pg.evaluate("document.querySelector('#resview').scrollTop=430"); pg.wait_for_timeout(300); pg.screenshot(path=f"{out}/ui_3_res.png")
    pg.click("button.nav[data-v=prod]"); pg.wait_for_timeout(4000)
    pg.screenshot(path=f"{out}/ui_5_prod.png")
    # scan a new area: open the first previously scanned area
    pg.click("button.nav[data-v=scan]"); pg.wait_for_timeout(2500)
    if pg.query_selector("#scList .src"):
        pg.click("#scList .src >> nth=0"); pg.wait_for_timeout(4000)
    pg.screenshot(path=f"{out}/ui_6_scan.png")
    # resources: upload the example drillhole tables (round trip)
    import tempfile, urllib.request, os
    tmp = tempfile.mkdtemp()
    files = {}
    for t in ("collar", "survey", "assay"):
        files[t] = os.path.join(tmp, f"example_{t}.csv")
        urllib.request.urlretrieve(f"http://127.0.0.1:8000/v1/resources/template/{t}.csv", files[t])
    pg.click("button.nav[data-v=res]"); pg.wait_for_timeout(800)
    pg.click("#resMode [data-m=up]")
    pg.set_input_files("#fCollar", files["collar"]); pg.set_input_files("#fAssay", files["assay"])
    pg.set_input_files("#fSurvey", files["survey"])
    pg.click("#runUp"); pg.wait_for_selector("#chartBM .main-svg", timeout=180000); pg.wait_for_timeout(1500)
    pg.evaluate("document.querySelector('#resview').scrollTop=520"); pg.wait_for_timeout(300)
    pg.screenshot(path=f"{out}/ui_3b_res_upload.png")
    m = b.new_page(viewport={"width": 390, "height": 844}, color_scheme="dark")
    m.goto("http://127.0.0.1:8000/#prod"); m.wait_for_timeout(5000)
    m.screenshot(path=f"{out}/ui_mobile_dark.png")
    b.close()
print("console errors:", errors or "none")
