"""Optional local browser check. Requires Playwright and a Chromium executable."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHECK = r"""() => {
  let count = 0;
  for (const nav of document.querySelectorAll('nav button')) {
    nav.click();
    for (const seed of ['0', '1']) {
      const selector = document.querySelector('#seed');
      selector.value = seed;
      selector.dispatchEvent(new Event('change'));
      const groups = Array.from(document.querySelectorAll('.options'));
      function visit(i) {
        if (i < groups.length) {
          for (const option of groups[i].children) {
            option.click();
            visit(i + 1);
          }
          return;
        }
        const p = policy();
        if (!p || !row()) throw Error('Unknown policy');
        if (Math.abs(+document.querySelector('#position').textContent - p.error[0]) > 0.0051) {
          throw Error('Incorrect displayed position error');
        }
        for (let j=0; j<p.rounds.length; j++) {
          if (p.rounds.length > 1) document.querySelectorAll('#rounds button')[j].click();
          if (document.querySelector('#which').textContent !== 'Selected #' + p.rounds[j].action ||
              document.querySelectorAll('#bars rect').length !== 64) throw Error('Invalid chart');
          count++;
        }
        if (document.documentElement.scrollWidth > innerWidth) throw Error('Horizontal overflow');
      }
      visit(0);
    }
  }
  return count;
}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=Path, help="Optional existing Chromium executable")
    args = parser.parse_args()
    issues = []
    counts = {}
    opts = {} if args.chromium is None else dict(executable_path=str(args.chromium.resolve()))
    with sync_playwright() as runner:
        browser = runner.chromium.launch(
            headless=True, args=["--disable-dev-shm-usage", "--disable-gpu"], **opts
        )
        try:
            for width, height in [(1360, 990), (390, 844)]:
                page = browser.new_page(viewport={"width": width, "height": height}, offline=True)
                page.on("pageerror", lambda e: issues.append(str(e)))
                page.on(
                    "request",
                    lambda r: issues.append(r.url) if not r.url.startswith("file:") else None,
                )
                page.goto((ROOT / "demos/index.html").as_uri())
                page.wait_for_selector("#scene path", timeout=6000)
                counts[width] = page.evaluate(CHECK)
                page.locator("#play").click()
                page.wait_for_function(
                    "() => +document.querySelector('#time').value > 0 && +document.querySelector('#time').value < 25",
                    timeout=5000,
                )
                page.locator("#play").click()
                page.close()
        finally:
            browser.close()
    if issues or counts != {1360: 144, 390: 144}:
        raise ValueError((issues, counts))
    print("PASS offline demo for desktop and mobile", counts)


if __name__ == "__main__":
    main()
