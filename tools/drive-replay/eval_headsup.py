"""Score drive-mode heads-up filters on replayed looks against hand labels.

    python eval_headsup.py <labels.json> <drive>=<sweep.jsonl> [<drive>=<sweep.jsonl> ...]
                           [--config 4x0] [--out report.md]

Input rows come from headsup_sweep.py (one look every 2.5 s per config). A look's answer
goes through the app's verdict filter; a "speak" answer is put in a category (person,
cyclist, vehicle, bus, cones, ...) and is correct when the label for that moment lists the
category (a vehicle answer is also correct for a bus or parked cars). Filters compared:

- base: what the app spoke before this change (verdict + repeat filter).
- conf>=X: also require the first sentence's mean token log probability >= X.
- two: also require the previous look to have named the same category.
- two+conf: both.
- check>=X: also require the yes/no check (verify_probe.py, same frames and size) to give
  "yes" at least probability X for the named category. Needs --verify files.
- two+check: two-in-a-row and the check.

Cadence: looks every 2.5 s or 5 s (every second row, both offsets counted). Events are runs
of consecutive labelled times with the same category (parked cars are not events). An event
is caught when a correct heads-up of its category is spoken while it lasts or one look after.
Delay is how much later than with `base` the first correct heads-up of a caught event comes.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from headsup_filters import verdict, category, confidence, words, similarity  # noqa: E402

EVENT_CATS = ["ped", "vehicle", "bus", "cones"]
MATCH = {"vehicle": {"vehicle", "bus", "parked"}, "bus": {"bus"}, "ped": {"ped"},
         "cyclist": {"cyclist"}, "cones": {"cones"}}


def labels_at(spec, t):
    out = set()
    for a, b, cats in spec["ranges"]:
        if a - 1e-6 <= t <= b + 1e-6:
            out |= set(cats)
    return out


def is_true(spec, t, cat):
    if cat is None:
        return False
    if any(abs(t - ft) < 1e-6 and fc == cat for ft, fc in spec.get("false", [])):
        return False
    return bool(MATCH.get(cat, set()) & labels_at(spec, t))


def events(spec, times):
    out = []
    for cat in EVENT_CATS:
        run = None
        for t in times:
            if cat in labels_at(spec, t):
                run = [run[0], t] if run else [t, t]
            elif run:
                out.append((cat, *run)); run = None
        if run:
            out.append((cat, *run))
    return out


CHECK_KEY = {"ped": "ped", "cyclist": "cyclist", "vehicle": "vehicle", "bus": "bus", "cones": "cones"}


def simulate(looks, mode, threshold, two_needs_conf=False):
    """looks: list of dicts in time order (one cadence). Returns spoken [(t, cat, sentence, ok)]."""
    spoken, recent = [], []
    prev_cat = None
    for lk in looks:
        v = lk["verdict"]
        cat = category(v[1]) if v[0] == "speak" else None
        conf_ok = lk["conf"] is not None and lk["conf"] >= threshold
        check = lk.get("check", {}).get(CHECK_KEY.get(cat, ""), None)
        speak = v[0] == "speak"
        if mode in ("conf", "two+conf") and not conf_ok:
            speak = False
        if mode in ("check", "two+check") and not (check is not None and check >= threshold):
            speak = False
        if mode in ("two", "two+conf", "two+check") and not (cat is not None and cat == prev_cat):
            speak = False
        if speak:
            w = words(v[1])
            recent = [(rw, rt) for rw, rt in recent if lk["t"] - rt <= 30]
            if any(similarity(rw, w) >= 0.6 for rw, _ in recent):
                speak = False
            else:
                recent.append((w, lk["t"]))
        if speak:
            spoken.append((lk["t"], cat, v[1], lk["ok"]))
        # The confirmation looks at what the previous look named, spoken or not.
        prev_cat = cat if (v[0] == "speak" and (not two_needs_conf or conf_ok)) else None
    return spoken


def score(spoken, evs, step):
    caught = {}
    for i, (cat, a, b) in enumerate(evs):
        for t, c, _, ok in spoken:
            if ok and a - 1e-6 <= t <= b + step + 1e-6 and (c == cat or (c == "vehicle" and cat == "bus")):
                caught[i] = t
                break
    n_true = sum(1 for s in spoken if s[3])
    return {"spoken": len(spoken), "true": n_true, "caught": caught, "events": len(evs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("drives", nargs="+")
    ap.add_argument("--config", default="4x0")
    ap.add_argument("--thresholds", default="-0.6,-0.8,-1.0,-1.2")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--verify", nargs="*", default=[], help="<drive>=<verify.jsonl>")
    ap.add_argument("--checks", default="0.1,0.2,0.3,0.4")
    ap.add_argument("--verify-config", help="frame setting of the check (default: --config)")
    args = ap.parse_args()
    labels = json.loads(Path(args.labels).read_text())

    verify = {}
    for item in args.verify:
        name, path = item.split("=")
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r["config"] == (args.verify_config or args.config):
                verify[(name, r["t"])] = r
    per_drive = {}
    for item in args.drives:
        name, path = item.split("=")
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        rows = sorted((r for r in rows if r["kind"] == "look" and r["config"] == args.config),
                      key=lambda r: r["t"])
        looks = []
        for r in rows:
            text = r["text"].replace("<think></think>", "").strip()
            v = verdict(text)
            mean, first, low = confidence(r)
            cat = category(v[1]) if v[0] == "speak" else None
            looks.append({"t": r["t"], "text": text, "verdict": v, "conf": mean, "first": first,
                          "min": low, "ok": v[0] == "speak" and is_true(labels[name], r["t"], cat),
                          "cat": cat, "check": verify.get((name, r["t"]), {})})
        per_drive[name] = looks
        if args.dump:
            for lk in looks:
                ck = lk["check"].get(CHECK_KEY.get(lk["cat"], ""), None)
                print(f"{name[-8:-3]} {int(lk['t'])//60}:{lk['t']%60:04.1f} {lk['verdict'][0]:7s} "
                      f"chk={'-' if ck is None else round(ck, 2)} "
                      f"{str(lk['cat']):8s} ok={int(lk['ok'])} conf={lk['conf'] if lk['conf'] is None else round(lk['conf'],2)} "
                      f"p1={lk['first'] if lk['first'] is None else round(lk['first'],2)} | {lk['text'][:70]}")

    # Separation of the confidence score on speak candidates (2.5 s grid, all looks).
    cands = [lk for looks in per_drive.values() for lk in looks if lk["verdict"][0] == "speak"]
    def auc(key):
        pos = [lk[key] for lk in cands if lk["ok"] and lk[key] is not None]
        neg = [lk[key] for lk in cands if not lk["ok"] and lk[key] is not None]
        if not pos or not neg:
            return float("nan"), len(pos), len(neg)
        wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        return wins / (len(pos) * len(neg)), len(pos), len(neg)
    print(f"config {args.config}: speak candidates {len(cands)}")
    for lk in cands:
        lk["chk"] = lk["check"].get(CHECK_KEY.get(lk["cat"], ""), None)
    for key in ("conf", "first", "min", "chk"):
        a, npos, nneg = auc(key)
        print(f"  AUC {key:5s} {a:.2f}  (true {npos}, false {nneg})")

    thresholds = [float(x) for x in args.thresholds.split(",")]
    checks = [float(x) for x in args.checks.split(",")] if verify else []
    modes = [("base", None)] + [("conf", t) for t in thresholds] + [("two", None)] + \
            [("two+conf", t) for t in thresholds] + [("check", t) for t in checks] + \
            [("two+check", t) for t in checks]
    print(f"\n| cadence | filter | spoken | correct | precision | events caught | recall | mean extra delay |")
    print("|---|---|---|---|---|---|---|---|")
    for step, stride in ((2.5, 1), (5.0, 2)):
        base_caught = {}
        for mode, thr in modes:
            tot = defaultdict(int); delays = []
            for name, looks in per_drive.items():
                times = [lk["t"] for lk in looks]
                evs = events(labels[name], times)
                for off in range(stride):
                    seq = looks[off::stride]
                    sp = simulate(seq, mode.split(":")[0], thr if thr is not None else -99)
                    sc = score(sp, evs, step)
                    tot["spoken"] += sc["spoken"]; tot["true"] += sc["true"]
                    tot["events"] += sc["events"]; tot["caught"] += len(sc["caught"])
                    key = (name, off)
                    if mode == "base":
                        base_caught[key] = sc["caught"]
                    else:
                        for i, t in sc["caught"].items():
                            if i in base_caught[key]:
                                delays.append(t - base_caught[key][i])
            prec = tot["true"] / tot["spoken"] if tot["spoken"] else float("nan")
            rec = tot["caught"] / tot["events"] if tot["events"] else float("nan")
            label = mode if thr is None else f"{mode} {thr:+.2g}"
            d = f"{sum(delays)/len(delays):+.1f} s" if delays else "-"
            print(f"| {step:.1f} s | {label} | {tot['spoken']} | {tot['true']} | {prec:.2f} | "
                  f"{tot['caught']}/{tot['events']} | {rec:.2f} | {d if mode != 'base' else '-'} |")


if __name__ == "__main__":
    main()
