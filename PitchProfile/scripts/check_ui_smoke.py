r"""Drive the real web interface in a browser against the real data folder, read-only.

Checks that the review desk loads a player, that the tabs and menus show only what exists, that
evidence views switch, that the match library opens a half, and that nothing throws, returns an
error or tries to change data (any POST, PUT or DELETE fails the run).

Usage (from PitchProfile/): .\.venv\Scripts\python.exe scripts\check_ui_smoke.py
Needs Playwright and an installed Chrome or Edge. Screenshots and the report go to .runtime/ui-smoke-*.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    artifacts = ROOT / '.runtime' / ('ui-smoke-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    artifacts.mkdir(parents=True)
    report = {'passed': False, 'checks': [], 'page_errors': [], 'console_errors': [], 'failed_requests': [], 'writes': []}
    process = None
    try:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        with (artifacts / 'server.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable, 'run.py', '--port', str(port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            for _ in range(150):
                if process.poll() is not None:
                    raise RuntimeError('Test server failed; see server.log')
                try:
                    with urlopen(url + '/api/status', timeout=1):
                        break
                except OSError:
                    time.sleep(.2)
            with sync_playwright() as pw:
                try:
                    browser = pw.chromium.launch(channel='chrome', headless=True)
                except Exception:
                    browser = pw.chromium.launch(channel='msedge', headless=True)
                page = browser.new_page(base_url=url, viewport={'width': 1440, 'height': 1000})
                page.set_default_timeout(60000)
                page.on('pageerror', lambda e: report['page_errors'].append(str(e)))
                page.on('console', lambda m: report['console_errors'].append(m.text) if m.type == 'error' and not m.text.startswith('Failed to load resource') else None)   # failed loads are reported by the response check
                page.on('response', lambda r: report['failed_requests'].append(f'{r.status} {r.url}') if r.status >= 400 and 'favicon' not in r.url else None)
                page.on('request', lambda r: report['writes'].append(f'{r.method} {r.url}') if r.method in ('POST', 'PUT', 'DELETE', 'PATCH') else None)
                try:
                    run_checks(page, report, artifacts)
                    assert not report['page_errors'], report['page_errors']
                    assert not report['console_errors'], report['console_errors']
                    assert not report['failed_requests'], report['failed_requests']
                    assert not report['writes'], report['writes']
                    report['passed'] = True
                except Exception:
                    page.screenshot(path=str(artifacts / 'failure.png'), full_page=True)
                    raise
                finally:
                    browser.close()
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'], flush=True)
    finally:
        (artifacts / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('Report: ' + str(artifacts / 'report.json'), flush=True)
        if process and process.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=15)
            else:
                process.terminate()
    return 0 if report['passed'] else 1


def run_checks(page, report, artifacts):
    def passed(name):
        report['checks'].append(name)
        print('PASS ' + name, flush=True)

    def ready(pid=None):
        page.wait_for_function('(pid) => reviewDesk.ready && (!pid || state.pid === pid) && !document.querySelector("#label-workbench").inert', arg=pid)

    page.goto('/', wait_until='domcontentloaded')
    expect(page.locator('#library')).to_be_visible()
    page.locator('.featured').click()
    marker = page.locator('.map-player').first
    marker.focus()
    marker.press('Enter')
    expect(page.locator('.profile-open')).to_be_visible()
    expect(page.locator('.profile-location')).to_contain_text('third')
    heights = []                                                               # the layout must not move as the time changes
    for share in (.2, .35, .5, .7):
        page.locator('#scrub').evaluate("(s, v) => { s.value = Number(s.max) * v; s.dispatchEvent(new Event('input', {bubbles: true})); }", share)
        page.wait_for_timeout(500)
        heights.append(page.evaluate("[...document.querySelectorAll('#profile, #board-key, #feed, .analysis-grid')].map(e => Math.round(e.getBoundingClientRect().height)).join()"))
    assert len(set(heights)) == 1, ('the page shifts as the time changes', heights)
    expect(page.locator('#board-teams > div')).to_have_count(2)
    page.locator('[data-map-layer="shape"]').click()
    expect(page.locator('#team-shapes polygon')).to_have_count(0)
    page.locator('[data-map-layer="shape"]').click()
    expect(page.locator('#team-shapes polygon').first).to_be_attached()
    page.locator('[data-map-layer="thirds"]').click()
    expect(page.locator('#map-thirds')).to_have_attribute('visibility', 'visible')
    page.locator('#map-enlarge').click()
    expect(page.locator('#map-dialog #pitch')).to_be_visible()
    page.locator('#map-play').click()
    expect(page.locator('#map-play')).to_have_text('Pause replay')
    page.locator('#map-play').click()
    page.keyboard.press('Escape')
    expect(page.locator('.replay-grid #pitch')).to_be_visible()
    passed('map layers, selected-player location and expanded board playback')
    page.locator('#overlay').click()
    expect(page.locator('#overlay')).to_have_attribute('aria-pressed', 'false')
    page.locator('#overlay').click()
    page.locator('#model-nav [data-tab="all"]').click()
    expect(page.locator('.pipeline-step')).to_have_count(5)
    expect(page.locator('#signal-A')).to_contain_text('boxes')
    expect(page.locator('#stage-detail .segment-panel')).to_have_count(5)
    expect(page.locator('#pipeline-clock')).to_have_text(page.locator('#clock').inner_text())
    page.screenshot(path=str(artifacts / 'all-models.png'))
    for key in 'ABCDE':
        page.locator('#model-nav [data-tab="' + key + '"]').click()
        expect(page.locator('#stage-banner')).to_contain_text('GROUP ' + key)
        expect(page.locator('#model-dashboard .ins-stats').first).to_be_visible()      # the group's dashboard is the first view
        page.locator('[data-inspect="research"]').click()
        expect(page.locator('#model-research .report-card').first).to_be_visible()
        page.locator('[data-inspect="live"]').click()
        expect(page.locator('#screen')).to_be_visible()
        expect(page.locator('#stage-detail')).to_be_visible()
        if key == 'C':
            expect(page.locator('#identity-crops img').first).to_be_visible()
    expect(page.locator('#workspace-nav .nav-btn')).to_have_text(['Match centre', 'Match stats', 'Match library', 'Live'])
    page.evaluate("location.hash = '#performance'")          # the removed tab's old address opens the library
    expect(page.locator('#library')).to_be_visible()
    page.locator('#workspace-nav [data-tab="live"]').click()
    expect(page.locator('#live-form')).to_be_visible()
    expect(page.locator('#live-match option').first).to_be_attached()
    page.screenshot(path=str(artifacts / 'live.png'))
    page.locator('#workspace-nav [data-tab="centre"]').click()
    expect(page.locator('#replay-workspace')).to_be_visible()
    expect(page.locator('#overlay-groups [data-group]:not(.all)')).to_have_count(5)
    page.locator('#overlay-groups [data-group="B"]').click()
    expect(page.locator('#overlay-groups [data-group="B"]')).to_have_attribute('aria-pressed', 'false')
    expect(page.locator('#stage-hud')).to_contain_text('A C D E')
    page.locator('#overlay-groups [data-group="all"]').click()
    expect(page.locator('#stage-hud')).to_have_text('MODEL OVERLAY')
    page.locator('#overlay').click()
    expect(page.locator('#overlay-groups')).to_be_hidden()
    page.locator('#overlay').click()
    expect(page.locator('#overlay-groups')).to_be_visible()
    passed('no performance tab, its old address opens the library, the Live page loads and overlay groups switch')
    page.locator('#stat-scope').select_option('elapsed')                      # Model estimates follows the video
    expect(page.locator('#stat-clock')).to_be_visible()
    expect(page.locator('#team-stats .stat-row')).to_have_count(4)
    expect(page.locator('#team-stats')).to_contain_text('Observed possession')
    page.locator('#scrub').evaluate("(s) => { s.value = Number(s.max) * .5; s.dispatchEvent(new Event('input', {bubbles: true})); }")
    page.wait_for_function("document.querySelector('#stat-clock').textContent !== '00:00'")
    page.locator('#stat-scope').select_option('full')
    expect(page.locator('#stat-clock')).to_be_hidden()
    page.locator('#workspace-nav [data-tab="stats"]').click()
    expect(page.locator('#match-stats .ms-teams')).to_be_visible()
    expect(page.locator('#match-stats table')).to_have_count(2)
    assert page.locator('#match-stats tbody tr').count() > 10
    page.locator('#match-stats [data-sort="5"]').first.click()
    expect(page.locator('#match-stats [data-sort="5"]').first).to_have_attribute('aria-pressed', 'true')
    page.screenshot(path=str(artifacts / 'match-stats.png'))
    page.locator('#workspace-nav [data-tab="centre"]').click()
    expect(page.locator('#replay-workspace')).to_be_visible()
    passed('Model estimates follows the video, and the Match stats page shows both teams and sorts the players')
    page.set_viewport_size({'width': 390, 'height': 844})
    page.locator('#map-enlarge').click()
    expect(page.locator('#map-dialog #pitch')).to_be_visible()
    assert page.locator('#map-dialog').evaluate('d => d.scrollWidth <= d.clientWidth + 1')
    page.keyboard.press('Escape')
    page.locator('#menu').click()
    page.locator('#workspace-nav [data-tab="live"]').click()
    expect(page.locator('#live-form')).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth + 1')
    page.screenshot(path=str(artifacts / 'live-mobile.png'))
    page.set_viewport_size({'width': 1440, 'height': 1000})
    passed('expanded map and the Live page fit a mobile viewport')
    page.locator('.review-link').click()
    expect(page.locator('nav button[data-tab]')).to_have_text(['Review players', 'Matches', 'Model performance'])
    expect(page.locator('nav button[aria-current="page"]')).to_have_text('Review players')
    page.locator('.tools-menu summary').click()
    expect(page.locator('.tools-menu button')).to_have_text(['Movement & tactics', 'Source profile & corrections'])
    page.locator('.tools-menu summary').click()
    passed('two main tabs and a tools menu with no rating, interval or model entries')

    ready()
    first = page.evaluate('state.pid')
    expect(page.locator('#mp-name')).not_to_be_empty()
    assert page.locator('#players button').count() > 1
    for gone in ('#mp-label', '#mp-roles', '#mp-bookmarks', '#queue-status', '#queue-progress', '#tab-learning', '#tab-intervals', '#tab-catalogue', '#tab-experiments'):
        assert page.locator(gone).count() == 0, gone
    page.screenshot(path=str(artifacts / 'review-desk.png'), full_page=True)
    passed('a player loads with footage controls and no rating form, bookmarks or status filter')

    page.locator('#mp-timeline button').first.wait_for()
    page.locator('#mp-forward').click()
    page.locator('[data-evidence-view="map"]').click()
    page.locator('#event-map-content').wait_for()
    page.wait_for_function('document.querySelector("#event-map-note").textContent !== "Loading pitch events…"')
    page.screenshot(path=str(artifacts / 'stats-and-maps.png'), full_page=True)
    page.locator('[data-evidence-view="video"]').click()
    passed('footage controls and the stats-and-maps view both work')

    page.locator('#mp-next').click()
    page.wait_for_function('(pid) => state.pid !== pid', arg=first)
    ready()
    passed('next player loads another player')

    page.locator('nav button[data-tab="data"]').click()
    page.locator('#learn-library table').wait_for()
    assert page.locator('#learn-library [data-open]').count() > 0
    page.locator('#learn-library [data-open]').first.click()
    page.wait_for_function('state.tab === "match"')
    ready()
    passed('the match library opens a half in the review desk')

    for tab in ('analysis', 'overview'):
        page.evaluate(f'changeTab("{tab}")')
        page.wait_for_function(f'!document.querySelector("#tab-{tab}").hidden')
    expect(page.locator('#tab-overview')).to_be_visible()
    assert 'Archetype' not in page.locator('#tab-overview').inner_text()
    page.screenshot(path=str(artifacts / 'overview.png'), full_page=True)
    passed('movement and source-profile screens open without errors or archetype wording')


if __name__ == '__main__':
    sys.exit(main())
