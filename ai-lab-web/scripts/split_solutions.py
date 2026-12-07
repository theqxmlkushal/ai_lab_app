#!/usr/bin/env python3
"""
Split q_ans.cpp (the all-in-one AI lab file) into one standalone,
compile-ready C++ file per practice problem.

Each generated file contains only:
  * the standard headers,
  * the shared helpers that the chosen problem actually needs,
  * the problem code itself,
  * a tiny main() that runs just that problem.

Run from anywhere:
    python ai-lab-web/scripts/split_solutions.py
"""

from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]          # F:\AI_Lab
SRC = ROOT / "q_ans.cpp"
PDF_TEXT = Path(__file__).resolve().parent / "problem_statements.txt"
OUT_DIR = ROOT / "solutions"
SITE = ROOT / "ai-lab-web"

# ---------------------------------------------------------------- line blocks
# (start, end) are inclusive, 1-based line numbers in q_ans.cpp.
BLOCKS = {
    "helpers":      (32, 61),     # rnd, rndR, gauss, clampD, Si, Sd, pad, printRow, banner, has, pickWeighted
    "graph":        (66, 105),    # Graph, pathStr, pathCost
    "search":       (108, 171),   # BFS, DFS, compareBfsDfs
    "dijkstra":     (174, 195),
    "bestfirst":    (198, 263),   # showOpen + A* / greedy best-first
    "grid":         (266, 345),   # warehouse grid + gridSearch
    "goalstack":    (612, 674),   # Action, V, makeAct, Item, goalStack
    "vec":          (613, 622),   # V(...) helper only
    "pop":          (710, 783),   # before() + problem12
    "csp":          (862, 993),   # CSP engine + problem data globals
    "tt_meta":      (885, 885),   # TTFAC / TTGRP only (for problem 61)
    "tt_names":     (1214, 1216), # TTN / TTFN course + faculty names (for problem 62)
    "ga":           (1264, 1358),
    "traffic":      (1363, 1382),
    "vm":           (1385, 1417),
    "toints":       (1417, 1417), # toInts() helper
    "eld":          (1419, 1447),
    "ev":           (1449, 1491),
    "sensor":       (1493, 1508),
    "net":          (1510, 1535),
    "ml_data":      (1540, 1560),
    "ml_fs":        (1540, 1613),
    "ml_mlp":       (1615, 1707),
    "xy":           (1711, 1711), # CX / CY arrays
    "aco_tsp":      (2351, 2384),
    "aco_path":     (2387, 2421),
    "pso":          (1965, 2036),
    "image":        (2296, 2325),
}

# ------------------------------------------------------------- problem chunks
# Each entry: number -> (list of block names, list of extra (start, end) ranges)
PROBLEMS = {
    1:  (["helpers", "graph", "bestfirst", "dijkstra"], [(350, 372)]),
    2:  (["helpers"], [(377, 490)]),
    3:  (["helpers", "graph", "search"], [(495, 513)]),
    4:  (["helpers", "graph", "search"], [(515, 526)]),
    5:  (["helpers", "graph", "search"], [(528, 548)]),
    6:  (["helpers", "graph", "bestfirst", "grid"], [(553, 575)]),
    7:  (["helpers", "graph", "bestfirst"], [(580, 595)]),
    8:  (["helpers", "graph", "bestfirst"], [(580, 588), (596, 607)]),
    9:  (["helpers", "goalstack"], [(676, 685)]),
    10: (["helpers", "goalstack"], [(687, 695)]),
    11: (["helpers", "goalstack"], [(697, 705)]),
    12: (["helpers", "goalstack", "pop"], []),
    13: (["helpers"], [(788, 854)]),
    14: (["helpers", "vec", "csp"], [(998, 1013)]),
    15: (["helpers", "vec", "csp"], [(1018, 1039)]),
    16: (["helpers", "csp"], [(1044, 1060)]),
    17: (["helpers", "vec", "csp"], [(1065, 1078)]),
    18: (["helpers", "csp"], [(1083, 1112)]),
    19: (["helpers", "vec", "csp"], [(1117, 1147)]),
    20: (["helpers", "csp"], [(1152, 1165)]),
    21: (["helpers", "csp"], [(1170, 1191)]),
    22: (["helpers", "csp"], [(1196, 1209)]),
    23: (["helpers", "ga"], [(1711, 1734)]),
    24: (["helpers", "vec", "ga"], [(1739, 1754)]),
    25: (["helpers", "vec", "ga"], [(1759, 1787)]),
    26: (["helpers", "ga", "ev", "toints"], [(1792, 1803)]),
    27: (["helpers", "vec", "ga"], [(1808, 1834)]),
    28: (["helpers", "ga", "vm"], [(1837, 1849)]),
    29: (["helpers", "vec", "ga", "traffic"], [(1854, 1864)]),
    30: (["helpers", "vec", "ga", "eld"], [(1869, 1884)]),
    31: (["helpers", "graph", "ga", "dijkstra", "net"], [(1889, 1901)]),
    32: (["helpers", "ga", "ml_fs"], [(1906, 1914)]),
    33: (["helpers", "ga", "ml_data", "ml_mlp"], [(1919, 1934)]),
    34: (["helpers", "ga", "sensor"], [(1939, 1959)]),
    35: (["helpers", "vec", "pso", "traffic"], [(2041, 2050)]),
    36: (["helpers", "pso", "ev"], [(2055, 2067)]),
    37: (["helpers", "pso", "vm"], [(2072, 2083)]),
    38: (["helpers", "pso", "sensor"], [(2088, 2104)]),
    39: (["helpers", "vec", "pso", "eld"], [(2109, 2122)]),
    40: (["helpers", "vec", "pso"], [(2127, 2159)]),
    41: (["helpers", "vec", "pso"], [(2164, 2205)]),
    42: (["helpers", "pso"], [(2210, 2240)]),
    43: (["helpers", "pso", "ml_data", "ml_mlp"], [(2245, 2259)]),
    44: (["helpers", "pso", "ml_fs"], [(2264, 2272)]),
    45: (["helpers", "pso", "graph", "dijkstra", "net"], [(2277, 2291)]),
    46: (["helpers", "pso", "image"], [(2326, 2345)]),
    47: (["helpers", "aco_tsp", "xy"], [(2426, 2444)]),
    48: (["helpers", "graph", "dijkstra", "aco_path"], [(2449, 2463)]),
    49: (["helpers", "graph", "dijkstra", "net", "aco_path"], [(2468, 2475)]),
    50: (["helpers", "aco_tsp", "xy"], [(2480, 2501)]),
    51: (["helpers"], [(2506, 2556)]),
    52: (["helpers", "grid"], [(2561, 2605)]),
    53: (["helpers"], [(2611, 2674)]),
    54: (["helpers"], [(2679, 2721)]),
    55: (["helpers", "ml_fs"], [(2726, 2764)]),
    56: (["helpers", "image"], [(2769, 2807)]),
    57: (["helpers", "sensor"], [(2812, 2869)]),
    58: (["helpers", "vec"], [(2874, 2912)]),
    59: (["helpers", "grid"], [(2917, 2926)]),
    60: (["helpers", "grid"], [(2927, 2939)]),
    61: (["helpers", "vec", "tt_meta"], [(1214, 1241)]),
    62: (["helpers", "vec", "csp", "tt_names"], [(1246, 1255)]),
}

TITLES = [
    "", "Ambulance dispatch - A*", "Connect-3 - Minimax + Alpha-Beta",
    "Campus evacuation - BFS & DFS", "Hospital delivery robot - BFS & DFS",
    "Water supply connectivity - DFS & BFS", "Smart city A* + warehouse grid A*",
    "Tourist route - A*", "Tourist route - Greedy Best-First",
    "Warehouse robot - Goal Stack Planning", "Smart home - Goal Stack Planning",
    "Hospital admission - Goal Stack Planning", "Symposium - Partial Order Planning",
    "Tic-Tac-Toe - Minimax", "Exam timetable - CSP", "Classroom allocation - CSP",
    "Shift scheduling - CSP", "Map colouring - CSP", "Airline crew assignment - CSP",
    "Job scheduling - CSP", "Delivery vehicle assignment - CSP",
    "Project group allocation - CSP", "N-Queens - CSP", "Delivery route (TSP) - GA",
    "Employee-task assignment - GA", "Exam timetable - GA", "EV delivery energy - GA",
    "Production scheduling - GA", "Cloud task to VM - GA", "Traffic signal timing - GA",
    "Economic load dispatch - GA", "Network routing - GA", "Feature selection - GA",
    "Neural net hyper-parameters - GA", "Sensor placement - GA",
    "Traffic signal timing - PSO", "EV fleet energy - PSO", "Cloud task to VM - PSO",
    "Sensor placement - PSO", "Economic load dispatch - PSO", "Production allocation - PSO",
    "Water pumping energy - PSO", "Solar panel tilt - PSO",
    "Neural net hyper-parameters - PSO", "Feature selection - Binary PSO",
    "Network routing - PSO", "Image segmentation - PSO (Otsu)",
    "Delivery route (TSP) - ACO", "Ambulance route - ACO", "Network routing - ACO",
    "Tourist itinerary - ACO", "Job sequencing - ACO", "Warehouse robot path - ACO",
    "EV route with charging - ACO", "Water network design - ACO",
    "Feature selection - ACO", "Image segmentation - ACO", "Tower placement - ACO",
    "Exam timetable - ACO", "Warehouse robot - A*", "Warehouse robot - Best First",
    "Timetable - DFS backtracking", "Timetable - CSP",
]

HEADER = """/*
 * AI Lab - Practice Problem {n}: {title}
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q{n:02d}.cpp -o q{n:02d}
 * Run     : ./q{n:02d}          (Windows: q{n:02d}.exe)
 *
 * Random data uses rand(); rerun for a different sample.
 */

#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <string>
#include <queue>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
using namespace std;

const double INF = 1e18;
const double PI = 3.14159265358979;
bool interactive = false;

"""

MAIN = """
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {{
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem{n}();
    return 0;
}}
"""


def parse_statements() -> dict[int, str]:
    """Pull the 62 problem statements out of the extracted PDF text."""
    if not PDF_TEXT.exists():
        return {}
    text = PDF_TEXT.read_text(encoding="utf-8")
    chunks = re.split(r"(?m)^\s*(\d{1,2})\s*$", text)
    # chunks = ['', '1', body, '2', body, ...]
    result: dict[int, str] = {}
    for i in range(1, len(chunks) - 1, 2):
        num = int(chunks[i])
        body = chunks[i + 1]
        body = re.sub(r"(?m)^\s*[•·]\s*", "- ", body)
        body = re.sub(r"[ \t]+", " ", body)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if 1 <= num <= 62 and num not in result:
            result[num] = body
    return result


def main() -> None:
    lines = SRC.read_text(encoding="utf-8").splitlines()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    statements = parse_statements()

    solutions = {}
    for n in range(1, 63):
        block_names, extra_ranges = PROBLEMS[n]
        ranges = [BLOCKS[b] for b in block_names] + extra_ranges

        body_parts = []
        for start, end in ranges:
            part = "\n".join(lines[start - 1:end]).strip("\n")
            body_parts.append(part)

        code = HEADER.format(n=n, title=TITLES[n]) + "\n\n".join(body_parts) + MAIN.format(n=n)
        path = OUT_DIR / f"q{n:02d}.cpp"
        path.write_text(code, encoding="utf-8")

        solutions[str(n)] = {
            "title": TITLES[n],
            "statement": statements.get(n, ""),
            "code": code,
        }

    payload = "/* Generated by scripts/split_solutions.py - do not edit by hand. */\n"
    payload += "window.SOLUTIONS = " + json.dumps(solutions, ensure_ascii=False, indent=1) + ";\n"
    (SITE / "solutions.js").write_text(payload, encoding="utf-8")

    index = [
        "# Split solutions",
        "",
        "One standalone, compile-ready C++ file per practice problem.",
        "Each file includes only the shared helpers it needs and its own `main()`.",
        "",
        "| Q | File | Topic |",
        "| --- | --- | --- |",
    ]
    for n in range(1, 63):
        index.append(f"| {n} | [`q{n:02d}.cpp`](q{n:02d}.cpp) | {TITLES[n]} |")
    index += [
        "",
        "Compile any file with:",
        "",
        "```sh",
        "g++ -O2 -std=c++11 q07.cpp -o q07",
        "./q07",
        "```",
        "",
        "Regenerate with `python ai-lab-web/scripts/split_solutions.py`.",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(index), encoding="utf-8")

    missing = [n for n in range(1, 63) if n not in statements]
    print(f"Wrote {len(solutions)} C++ files to {OUT_DIR}")
    print(f"Wrote {SITE / 'solutions.js'}")
    if missing:
        print(f"Statements missing for: {missing}")


if __name__ == "__main__":
    main()
