"""Automated traffic simulator for the House Price Prediction FastAPI service.

Sends alternating traffic patterns to ``POST /predict`` to populate structured logs,
Prometheus metrics, and Grafana dashboards:
  1. Normal valid payloads matching the training data distribution (HTTP 200).
  2. Data drift payloads with extreme but schema-valid feature values (HTTP 200 + drift alerts).
  3. Invalid payloads that intentionally trigger Pydantic validation errors (HTTP 422).

Examples:
    python simulate.py --count 25 --delay 0.2
    python simulate.py --continuous --delay 0.5
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, Tuple

import requests

DEFAULT_URL = "http://localhost:8000/predict"
DEFAULT_COUNT = 30
DEFAULT_DELAY = 0.3
DEFAULT_TIMEOUT = 10.0

KNOWN_NEIGHBORHOODS = [
    "CollgCr",
    "NAmes",
    "OldTown",
    "Edwards",
    "Somerst",
    "NWAmes",
    "Gilbert",
    "NridgHt",
    "Sawyer",
    "BrkSide",
    "Crawfor",
    "NoRidge",
    "Timber",
    "Mitchel",
]

UNSEEN_NEIGHBORHOODS = [
    "FutureHeights",
    "SolarDistrict",
    "MetroSkyline",
    "QuantumPark",
]

VALID_QUALITY_GRADES = ["Ex", "Gd", "TA", "Fa"]

# Alternating 5-step traffic cycle: 60% normal, 20% drift, 20% invalid
TRAFFIC_CYCLE = ("normal", "normal", "drift", "normal", "invalid")


def generate_normal_payload(rng: random.Random) -> Dict[str, Any]:
    """Generate a realistic house feature payload aligned with training reference stats."""
    overall_qual = rng.choices([4, 5, 6, 7, 8, 9], weights=[8, 22, 28, 24, 13, 5], k=1)[0]
    gr_liv_area = round(rng.uniform(950.0, 2350.0), 1)
    garage_cars = rng.choices([1, 2, 3], weights=[25, 60, 15], k=1)[0]
    total_bsmt_sf = round(rng.uniform(600.0, 1650.0), 1)
    full_bath = rng.choices([1, 2], weights=[40, 60], k=1)[0]
    year_built = rng.randint(1950, 2009)
    lot_area = round(rng.uniform(6000.0, 15500.0), 1)

    return {
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
        "GarageCars": garage_cars,
        "TotalBsmtSF": total_bsmt_sf,
        "FullBath": full_bath,
        "YearBuilt": year_built,
        "LotArea": lot_area,
        "Neighborhood": rng.choice(KNOWN_NEIGHBORHOODS),
        "KitchenQual": rng.choices(VALID_QUALITY_GRADES, weights=[8, 40, 48, 4], k=1)[0],
        "ExterQual": rng.choices(VALID_QUALITY_GRADES, weights=[5, 35, 58, 2], k=1)[0],
    }


def generate_drift_payload(rng: random.Random) -> Dict[str, Any]:
    """Generate a schema-valid payload with extreme values that trigger z-score/category drift."""
    drift_variant = rng.choice(["luxury_outlier", "historic_outlier", "massive_lot_unseen"])

    if drift_variant == "luxury_outlier":
        return {
            "OverallQual": 10,
            "GrLivArea": round(rng.uniform(5500.0, 12000.0), 1),
            "GarageCars": rng.randint(5, 8),
            "TotalBsmtSF": round(rng.uniform(4000.0, 9500.0), 1),
            "FullBath": rng.randint(5, 8),
            "YearBuilt": rng.randint(2025, 2030),
            "LotArea": round(rng.uniform(75000.0, 180000.0), 1),
            "Neighborhood": rng.choice(UNSEEN_NEIGHBORHOODS),
            "KitchenQual": "Ex",
            "ExterQual": "Ex",
        }

    if drift_variant == "historic_outlier":
        return {
            "OverallQual": 1,
            "GrLivArea": round(rng.uniform(4200.0, 7500.0), 1),
            "GarageCars": rng.randint(5, 7),
            "TotalBsmtSF": round(rng.uniform(3200.0, 6000.0), 1),
            "FullBath": rng.randint(4, 6),
            "YearBuilt": rng.randint(1815, 1855),
            "LotArea": round(rng.uniform(60000.0, 140000.0), 1),
            "Neighborhood": rng.choice(KNOWN_NEIGHBORHOODS),
            "KitchenQual": "Po",
            "ExterQual": "Po",
        }

    return {
        "OverallQual": 9,
        "GrLivArea": round(rng.uniform(6500.0, 15000.0), 1),
        "GarageCars": rng.randint(6, 9),
        "TotalBsmtSF": round(rng.uniform(4500.0, 11000.0), 1),
        "FullBath": rng.randint(4, 7),
        "YearBuilt": rng.randint(2022, 2029),
        "LotArea": round(rng.uniform(120000.0, 350000.0), 1),
        "Neighborhood": rng.choice(UNSEEN_NEIGHBORHOODS),
        "KitchenQual": "Ex",
        "ExterQual": "Gd",
    }


def generate_invalid_payload(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    """Generate an invalid payload guaranteed to trigger HTTP 422 validation errors."""
    base = generate_normal_payload(rng)
    invalid_cases = [
        (
            "out_of_range_overall_qual",
            {**base, "OverallQual": 15},
        ),
        (
            "negative_living_area",
            {**base, "GrLivArea": -850.0},
        ),
        (
            "invalid_kitchen_grade",
            {**base, "KitchenQual": "UltraLuxury"},
        ),
        (
            "boolean_for_numeric",
            {**base, "LotArea": True},
        ),
        (
            "missing_required_fields",
            {
                "OverallQual": 7,
                "GrLivArea": 1600.0,
                "Neighborhood": "CollgCr",
            },
        ),
        (
            "extra_forbidden_field",
            {**base, "UnexpectedExtraField": "not_allowed"},
        ),
        (
            "numeric_neighborhood",
            {**base, "Neighborhood": "12345"},
        ),
    ]
    return rng.choice(invalid_cases)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the traffic simulator."""
    parser = argparse.ArgumentParser(
        description=(
            "Send automated normal, data-drift, and invalid requests to the "
            "House Price Prediction FastAPI /predict endpoint."
        )
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_URL,
        help=f"Target prediction endpoint URL (default: {DEFAULT_URL}).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        help=f"Total number of requests to send in bounded mode (default: {DEFAULT_COUNT}).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help=f"Delay in seconds between consecutive requests (default: {DEFAULT_DELAY}).",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Run continuously until interrupted (Ctrl+C); ideal for live Grafana demos.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"HTTP request timeout in seconds (default: {DEFAULT_TIMEOUT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible traffic generation.",
    )
    return parser.parse_args()


def send_single_request(
    session: requests.Session,
    url: str,
    payload: Dict[str, Any],
    timeout: float,
) -> Tuple[int, Dict[str, Any] | str, float]:
    """Send a single POST request and return (status_code, parsed_body, elapsed_ms)."""
    start = time.perf_counter()
    response = session.post(url, json=payload, timeout=timeout)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    try:
        body: Dict[str, Any] | str = response.json()
    except ValueError:
        body = response.text
    return response.status_code, body, elapsed_ms


def run_simulation(args: argparse.Namespace) -> int:
    """Execute the traffic simulation loop and print summary statistics."""
    if not args.continuous and args.count <= 0:
        print("Error: --count must be greater than 0 unless --continuous is set.", file=sys.stderr)
        return 2
    if args.delay < 0:
        print("Error: --delay must be >= 0.", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    session = requests.Session()
    scenario_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    mode_label = "CONTINUOUS (press Ctrl+C to stop)" if args.continuous else f"BOUNDED ({args.count} requests)"
    print("=" * 78)
    print("House Price Prediction API Traffic Simulator")
    print(f"Target URL : {args.url}")
    print(f"Mode       : {mode_label}")
    print(f"Delay      : {args.delay:.2f}s")
    print("=" * 78)

    sent = 0
    try:
        while args.continuous or sent < args.count:
            scenario = TRAFFIC_CYCLE[sent % len(TRAFFIC_CYCLE)]
            sent += 1
            scenario_counts[scenario] += 1

            sub_label = ""
            if scenario == "normal":
                payload = generate_normal_payload(rng)
            elif scenario == "drift":
                payload = generate_drift_payload(rng)
            else:
                sub_label, payload = generate_invalid_payload(rng)

            try:
                status_code, body, elapsed_ms = send_single_request(
                    session=session,
                    url=args.url,
                    payload=payload,
                    timeout=args.timeout,
                )
                status_counts[str(status_code)] += 1

                if status_code == 200 and isinstance(body, dict):
                    price = body.get("predicted_price", 0.0)
                    api_latency = body.get("latency_ms", 0.0)
                    print(
                        f"[{sent:>4}] {scenario.upper():<7} -> HTTP {status_code} | "
                        f"price=${price:>10,.2f} | api={api_latency:>6.2f}ms | "
                        f"rtt={elapsed_ms:>6.2f}ms | GrLivArea={payload['GrLivArea']}"
                    )
                elif isinstance(body, dict):
                    err_name = body.get("error", "Error")
                    req_id = body.get("request_id", "-")
                    reason = f" ({sub_label})" if sub_label else ""
                    print(
                        f"[{sent:>4}] {scenario.upper():<7} -> HTTP {status_code} | "
                        f"{err_name}{reason} | req_id={req_id} | rtt={elapsed_ms:>6.2f}ms"
                    )
                else:
                    print(
                        f"[{sent:>4}] {scenario.upper():<7} -> HTTP {status_code} | "
                        f"rtt={elapsed_ms:>6.2f}ms | body={str(body)[:80]}"
                    )
            except requests.RequestException as exc:
                status_counts["connection_error"] += 1
                print(
                    f"[{sent:>4}] {scenario.upper():<7} -> REQUEST ERROR | {exc}",
                    file=sys.stderr,
                )

            if args.delay > 0 and (args.continuous or sent < args.count):
                time.sleep(args.delay)

    except KeyboardInterrupt:
        print("\nSimulation stopped by user (Ctrl+C).")
    finally:
        session.close()

    print("-" * 78)
    print("Simulation Summary")
    print(f"  Total sent        : {sent}")
    print(
        f"  Scenarios         : normal={scenario_counts['normal']}, "
        f"drift={scenario_counts['drift']}, invalid={scenario_counts['invalid']}"
    )
    status_summary = ", ".join(f"{code}={count}" for code, count in sorted(status_counts.items()))
    print(f"  HTTP status codes : {status_summary or 'none'}")
    print("-" * 78)

    return 1 if status_counts["connection_error"] == sent and sent > 0 else 0


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    return run_simulation(args)


if __name__ == "__main__":
    raise SystemExit(main())
