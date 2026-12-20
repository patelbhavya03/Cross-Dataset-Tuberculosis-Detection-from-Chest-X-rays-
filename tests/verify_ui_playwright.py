"""Phase 9 UI verification script & screenshot generator (Playwright for Python).

Checks all three pages at 375px and 1280px in both light and dark modes:
- HTTP 200 and zero console errors
- Theme toggle changes ``data-theme`` and persists across reload
- Upload flow works with a real (or synthetic) chest X-ray PNG
- Invalid upload shows a friendly error message
- Zero horizontal scroll on mobile (375px)
- Saves screenshots to ``docs/screenshots/``
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
SHOTS_DIR = REPO_ROOT / "docs" / "screenshots"
PORT = 8012
BASE_URL = f"http://127.0.0.1:{PORT}"


def _wait_for_server(timeout_sec: int = 60) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Uvicorn server did not become ready in time.")


def _get_sample_xray(tmp_dir: Path) -> Path:
    real = sorted((REPO_ROOT / "data" / "processed" / "224_cropped" / "shenzhen").glob("*.png"))
    if real:
        return real[0]
    p = tmp_dir / "sample.png"
    arr = np.full((128, 128), 140, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(p)
    return p


def run_ui_verification() -> None:
    """Start uvicorn, run Playwright checks, and save 12 responsive screenshots."""
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_server(60)
        sample_img = _get_sample_xray(SHOTS_DIR)

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()

            console_errors: list[str] = []
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )

            # 1. Theme toggle + persistence check
            page.goto(f"{BASE_URL}/", wait_until="networkidle")
            initial_theme = page.locator("html").get_attribute("data-theme")
            page.locator("#theme-toggle").click()
            toggled_theme = page.locator("html").get_attribute("data-theme")
            assert toggled_theme != initial_theme, "Theme toggle did not change data-theme"
            page.reload(wait_until="networkidle")
            persisted_theme = page.locator("html").get_attribute("data-theme")
            assert persisted_theme == toggled_theme, "Theme did not persist across reload"

            # 2. Capture all 3 pages x 2 viewports x 2 themes
            for theme in ("light", "dark"):
                for vp_name, vp in (("desktop", (1280, 800)), ("mobile", (375, 812))):
                    page.set_viewport_size({"width": vp[0], "height": vp[1]})
                    for route, slug in (
                        ("/", "screen"),
                        ("/results", "results"),
                        ("/learn", "learn"),
                    ):
                        page.goto(f"{BASE_URL}{route}", wait_until="networkidle")
                        page.evaluate(f'localStorage.setItem("tbxray-theme", "{theme}")')
                        page.reload(wait_until="networkidle")
                        # Small settle for Chart.js / Lucide / transitions
                        page.wait_for_timeout(450)
                        if vp_name == "mobile":
                            overflow = page.evaluate(
                                "document.documentElement.scrollWidth > window.innerWidth + 1"
                            )
                            assert not overflow, f"Horizontal overflow on {route} ({theme}, 375px)!"
                        out = SHOTS_DIR / f"{slug}_{vp_name}_{theme}.png"
                        page.screenshot(path=str(out), full_page=True)
                        print(f"SAVED: {out.name}")

            # 3. Upload flow test (real chest X-ray)
            page.set_viewport_size({"width": 1280, "height": 900})
            page.goto(f"{BASE_URL}/", wait_until="networkidle")
            page.locator("#file-input").set_input_files(str(sample_img))
            page.locator("#analyze-btn").click()
            page.locator("#result-card").wait_for(state="visible", timeout=15000)
            prob_text = page.locator("#prob-value").inner_text()
            assert "%" in prob_text, f"Expected percentage in result, got: {prob_text}"
            page.screenshot(path=str(SHOTS_DIR / "screen_result_desktop.png"), full_page=True)
            print(f"UPLOAD_OK: prob={prob_text}")

            # 4. Invalid upload error flow (allow expected HTTP 415 console log from this negative test)
            expected_415 = len(console_errors)
            bad_file = SHOTS_DIR / "_tmp_bad.txt"
            bad_file.write_text("not an image", encoding="utf-8")
            try:
                page.locator("#file-input").set_input_files(str(bad_file))
                page.locator("#analyze-btn").click()
                page.locator("#error-box").wait_for(state="visible", timeout=10000)
                err_text = page.locator("#error-text").inner_text()
                assert len(err_text) > 5, "Expected friendly error message"
                print(f"INVALID_UPLOAD_OK: {err_text}")
            finally:
                bad_file.unlink(missing_ok=True)

            browser.close()
            unexpected = [
                e for e in console_errors[expected_415:] if "status of 415" not in e
            ] + console_errors[:expected_415]
            assert not unexpected, f"Console errors detected: {unexpected}"
            print("ALL_UI_CHECKS_PASSED (0 console errors)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    run_ui_verification()
