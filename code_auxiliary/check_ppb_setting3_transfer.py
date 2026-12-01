"""check_ppb_setting3_transfer.py

0.4-nat rule (agreed 2026-11-22) for the P+P_gm+B ensemble members along both slices, for the new setting 3
(ext3 trial zr8o6ys9, _nbest2; make_ppb_setting3_ext_rand16.py) next to settings 1 (31l8dqjp) and 2 (b1q72uvf,
_nbest1): at each cut a member fails if its best val NLL is more than 0.4 nats above the best member there. A failed
member is retrained with the next seed, which replaces it. Checked at kb0.27 / kb0.37 first (where the old setting 3
failed), then every slice point.

Best val losses come from the training logs (newest log per config). Setting 3 only from this job's logs
(SETTING3_LOGS): the superseded setting 3 (bydsd9rq) logs have the same config names. Settings 1-2 from all logs
(this job's too: it has the setting-2 kpgm0.27 retrain);
a seed-1 retrain of a member (e.g. setting 2 at kpgm0.27) is used in its place when it exists.

Reads logs only (seconds; login node is fine):
  python check_ppb_setting3_transfer.py            # kb0.27, kb0.37
  python check_ppb_setting3_transfer.py --all      # every kb- and kpgm-slice point
"""
import argparse
import re
from pathlib import Path

LOG_DIR = Path("/scratch/kstoreyf/muchisimocks/logs_v2")
RULE_NATS = 0.4
BASE = "pk_pgm_bispec_kp0.37_kpgm{kpgm}_kb{kb}_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32_ntrain10000" \
       "_best-rand16-topkpgm0.37"
K_CUTS = ("0.11", "0.15", "0.18", "0.21", "0.24", "0.27", "0.31", "0.34", "0.37")
SETTING3_LOGS = "train_ppb_setting3_ext_rand16-*.out"
RE_TRAIN = re.compile(r"^train: \S*config_muchisimocks_(\S+)\.yaml", re.M)
RE_BEST = re.compile(r"epoch (\d+): val loss \S+ \(best (\S+),")


def train_logs(pattern="train_*.out", exclude=None):
    """{config name: (best val NLL, finished)}; newest log wins."""
    out = {}
    for f in sorted(LOG_DIR.glob(pattern), key=lambda p: p.stat().st_mtime):
        if exclude and f.match(exclude):
            continue
        t = f.read_text(errors="ignore").replace("\r", "\n")
        cfg, best = RE_TRAIN.findall(t), RE_BEST.findall(t)
        if cfg and best:
            out[cfg[-1]] = (float(best[-1][1]), "Saved model to" in t)
    return out


def member(logs, name, seeds=(1,)):
    """Seed-0 member, or its next-seed retrain if that exists (the retrain replaces it). -> (label, (nll, done))."""
    for s in sorted(seeds, reverse=True):
        if name + f"_seed{s}" in logs:
            return f"s{s}", logs[name + f"_seed{s}"]
    return "s0", logs.get(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="every slice point, not just kb0.27 / kb0.37")
    a = ap.parse_args()
    cuts = [("0.37", "0.27"), ("0.37", "0.37")]
    if a.all:
        cuts = [("0.37", kb) for kb in K_CUTS] + [(k, "0.24") for k in K_CUTS if k != "0.37"]
    old = train_logs()   # settings 1-2 from every log (incl. this job's setting-2 retrain); setting 3 from `new`
    new = train_logs(SETTING3_LOGS)
    print(f"{'kpgm':>5} {'kb':>5} | {'setting 1':>14} | {'setting 2 (b1q72uvf)':>22} | {'setting 3 (zr8o6ys9)':>22}")
    for kpgm, kb in cuts:
        base = BASE.format(kpgm=kpgm, kb=kb)
        mem = [member(old, base, seeds=()), member(old, base + "_nbest1"), member(new, base + "_nbest2", seeds=())]
        vals = [r[0] for _, r in mem if r is not None]
        best = min(vals) if vals else None
        cells = []
        for lab, r in mem:
            if r is None:
                cells.append("not trained")
                continue
            gap = r[0] - best
            v = ("FAIL" if gap > RULE_NATS else "ok") + ("" if r[1] else "(run)")
            cells.append(f"{r[0]:7.3f} {gap:+5.2f} {v}" + (f" {lab}" if lab != "s0" else ""))
        print(f"{kpgm:>5} {kb:>5} | {cells[0]:>14} | {cells[1]:>22} | {cells[2]:>22}")
    print(f"value, gap to the best member at that cut (nats); FAIL if > {RULE_NATS}. (run): still training, can improve. "
          "s1: seed-1 retrain used.")


if __name__ == "__main__":
    main()
