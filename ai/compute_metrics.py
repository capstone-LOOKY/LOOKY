import csv
import re
import sys
from statistics import median

POS = {"yes", "1", "true", "positive", "pos", "disaster", "y"}
BOX = re.compile(r"<-?\d+><-?\d+><-?\d+><-?\d+>\|<-?\d+>")


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def stats(rows):
    tp = fn = fp = tn = bad = 0
    for r in rows:
        gt = str(r["ground_truth"]).strip().lower() in POS
        pr = r["prediction"] == "yes"
        if r["prediction"] in ("error", "unclear"):
            bad += 1
        if gt and pr:
            tp += 1
        elif gt and not pr:
            fn += 1
        elif (not gt) and pr:
            fp += 1
        else:
            tn += 1
    n = tp + fn + fp + tn
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    acc = (tp + tn) / n if n else float("nan")
    return tp, fn, fp, tn, prec, rec, fpr, acc, bad


def show(name, rows):
    print("== %s (n=%d)" % (name, len(rows)))
    print("%-10s %4s %4s %4s %4s | %6s %6s %6s %6s | unclear/error" % ("", "TP", "FN", "FP", "TN", "prec", "recall", "FPR", "acc"))
    for label, sub in (("wildfire", [r for r in rows if r["disaster_type"] == "wildfire"]),
                       ("landslide", [r for r in rows if r["disaster_type"] == "landslide"]),
                       ("overall", rows)):
        if not sub:
            continue
        tp, fn, fp, tn, prec, rec, fpr, acc, bad = stats(sub)
        print("%-10s %4d %4d %4d %4d | %5.1f%% %5.1f%% %5.1f%% %5.1f%% | %d" % (
            label, tp, fn, fp, tn, prec * 100, rec * 100, fpr * 100, acc * 100, bad))
    pos_pred = [r for r in rows if r["prediction"] == "yes"]
    boxes = [m.group(0) for r in pos_pred for m in [BOX.search(r["raw_output"])] if m]
    if boxes:
        print("boxes: %d predicted-positive with box, %d distinct" % (len(boxes), len(set(boxes))))
    ts = [float(r["elapsed_ms"]) for r in rows if r["elapsed_ms"]]
    if ts:
        print("median elapsed: %.0f ms (reference only; GPU power-limited)" % median(ts))
    gts = sorted({str(r["ground_truth"]).strip().lower() for r in rows})
    print("ground_truth values seen:", gts)
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        show(p, load(p))