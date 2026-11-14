"""Takes the GUI screenshot used in the report (headless Edge/Chrome via CDP).

Usage: python tools/gui_screenshot.py <url> <out.png> [width] [height]
The Streamlit app must already be running.
"""
import asyncio, base64, json, os, subprocess, sys, tempfile, time, urllib.request

import websockets

BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
url, out = sys.argv[1], sys.argv[2]
w = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
h = int(sys.argv[4]) if len(sys.argv) > 4 else 1250
exe = next(b for b in BROWSERS if os.path.exists(b))
port = 9333
proc = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={port}",
                         f"--user-data-dir={tempfile.mkdtemp()}", f"--window-size={w},{h}",
                         "--hide-scrollbars", "about:blank"])
try:
    for _ in range(50):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
            ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
            break
        except Exception:
            time.sleep(0.2)

    async def run():
        async with websockets.connect(ws_url, max_size=50_000_000) as ws:
            n = 0

            async def call(method, **params):
                nonlocal n
                n += 1
                await ws.send(json.dumps({"id": n, "method": method, "params": params}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == n:
                        return msg.get("result", {})

            await call("Emulation.setDeviceMetricsOverride", width=w, height=h,
                       deviceScaleFactor=1.5, mobile=False)
            await call("Page.navigate", url=url)
            await asyncio.sleep(14)                      # let Streamlit render
            shot = await call("Page.captureScreenshot", format="png")
            with open(out, "wb") as f:
                f.write(base64.b64decode(shot["data"]))
    asyncio.run(run())
    print("saved", out)
finally:
    proc.kill()
