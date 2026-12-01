"""Network reachability diagnostic for the configured target URL."""

import argparse
import json
import sys
import time
import urllib.request


def check_url(url, timeout=10.0):
    started = time.monotonic()
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AutonomousWebTestingAgent-NetCheck/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 1)
        return response.status, elapsed_ms


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="Target URL to check")
    parser.add_argument("--config", default="sites_config.json",
                        help="Config file used when --url is omitted")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    url = args.url
    if not url:
        try:
            with open(args.config, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            url = cfg.get("portal_url")
        except Exception as exc:
            print(f"FAILED - Could not read '{args.config}': {exc}")
            return 1

    if not url:
        print("FAILED - No URL provided and no portal_url found in config.")
        return 1

    try:
        status, elapsed_ms = check_url(url, timeout=args.timeout)
        print(f"SUCCESS - {url} is reachable (HTTP {status}, {elapsed_ms} ms)")
        return 0
    except Exception as exc:
        print(f"FAILED - Cannot reach {url}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
