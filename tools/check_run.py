#!/usr/bin/env python3
"""Analysis checklist (AGENTS.md section 3) computed from the files of finished runs. Standard library only.

    python3 tools/check_run.py runs/si1550_defl_v4_s2 runs/si1550_defl_v2_h900
    python3 tools/check_run.py sc12_lut sc12_lut_refine_r1          # names under runs/ also work

Prints, for each run, every checklist item that can be computed from the files, with units and a status
(OK / CHECK / NOT AVAILABLE), and a comparison table when more than one run is given. Base reports on this output:
a value marked NOT AVAILABLE is not in the files, so it must not be quoted or estimated.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NA = "NOT AVAILABLE"


def load(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def eff(v):
    return v.get("eff") if isinstance(v, dict) else v


def shift_nm(key):
    m = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*(nm)?\s*", str(key))
    return float(m.group(1)) if m else None


def pct(x, nd=1):
    return f"{100 * x:.{nd}f} %" if isinstance(x, (int, float)) else NA


class Run:
    def __init__(self, arg):
        p = Path(arg)
        if not p.exists():
            p = ROOT / "runs" / arg
        self.path, self.name = p, p.name
        self.cfg = load(p / "config.json")
        self.summ = load(p / "summary.json")
        self.sc = load(p / "supercell.json")
        self.rob_eval = load(p / "robustness_eval.json")
        self.kind = "optimization" if self.summ else ("supercell" if self.sc else None)
        self.lines = []
        self.row = {"run": self.name}

    def out(self, s=""):
        self.lines.append(s)

    # ------------------------------------------------------------------ helpers
    def order_analysis(self):
        if self.summ and self.summ.get("order_analysis_binary"):
            return self.summ["order_analysis_binary"]
        if self.sc and self.sc.get("order_analysis"):
            return self.sc["order_analysis"]
        return None

    def targets(self):
        obj = (self.cfg or {}).get("objective", {})
        port = "R" if obj.get("port") == "reflection" else "T"
        orders = obj.get("orders") or [[1, 0]]
        return port, [f"{o[0]},{o[1]}" for o in orders]

    def tolerance(self):
        opt = (self.cfg or {}).get("optimizer", {})
        if opt.get("robust_mode") and opt.get("edge_shift_nm"):
            return float(opt["edge_shift_nm"]), f"edge_shift_nm of config.json ({opt.get('robust_mode')} robust optimization)"
        if not self.cfg:
            return 10.0, "no config.json: assumed ±10 nm, AGENTS.md §4.A"
        return 10.0, "not set in config.json (no robust optimization): assumed ±10 nm, AGENTS.md §4.A"

    # ------------------------------------------------------------------ checklist
    def analyse(self):
        self.out(f"## {self.name}  ({self.kind or 'UNKNOWN: no summary.json or supercell.json'})")
        if not self.kind:
            return
        self.geometry()
        self.energy()
        self.convergence()
        self.binarization()
        self.robustness()
        self.features()
        self.losses()
        self.library_gap()
        self.validation()

    def geometry(self):
        self.out("\nGeometry (config.json):")
        c = self.cfg
        if not c:
            self.out(f"  {NA} (no config.json; for a supercell see the atoms in supercell.json)")
            return
        lay = c.get("layer", {})
        self.out(f"  thickness {lay.get('thickness_nm', NA)} nm | period {c.get('period_nm', NA)} nm | "
                 f"wavelengths {c.get('wavelengths_nm', NA)} nm | core n {lay.get('core', {}).get('n', NA)} | "
                 f"substrate n {c.get('substrate', {}).get('n', NA)} | superstrate n {c.get('superstrate', {}).get('n', NA)}")
        opt = c.get("optimizer", {})
        self.out(f"  robust_mode {opt.get('robust_mode')} | edge_shift_nm {opt.get('edge_shift_nm')} | "
                 f"objective {c.get('objective', {}).get('type')} {c.get('objective', {}).get('orders')} "
                 f"pols {c.get('objective', {}).get('input_pols')}")

    def energy(self):
        self.out("\n1. Energy balance (T_total + R_total, lossless materials):")
        oa = self.order_analysis()
        if not oa:
            self.out(f"  {NA}")
            return
        for blk in oa:
            for p, pv in blk["pols"].items():
                t, r = pv.get("T_total"), pv.get("R_total")
                if t is None or r is None:
                    self.out(f"  {blk.get('wavelength_nm')} nm pol {p}: {NA}")
                    continue
                s = t + r
                self.out(f"  {blk.get('wavelength_nm')} nm pol {p}: T {t:.4f} + R {r:.4f} = {s:.4f}  "
                         f"{'OK' if abs(1 - s) <= 0.01 else 'CHECK: deviation > 1 % (numerical problem or absorption)'}")
        self.out("  (energy balance does not prove convergence: see item 2)")

    def convergence(self):
        self.out("\n2. Convergence (Fourier truncation):")
        cc = (self.summ or {}).get("convergence_check")
        if cc:
            rd = cc.get("rel_diff")
            st = "OK" if rd <= 0.02 else ("BORDERLINE (2-3 %)" if rd <= 0.03 else
                 "CHECK: above 3 % -> re-evaluate at a higher order (validation/rcwa_reference.py --order M N)")
            self.out(f"  check order {cc.get('order')}: FoM {cc.get('fom_binary'):.4f}, rel_diff {pct(rd, 2)}  {st}")
            self.row["rel_diff"] = pct(rd, 2)
        else:
            self.out(f"  convergence_check {NA}")
            self.row["rel_diff"] = NA
        refs = sorted(self.path.glob("rcwa_ref*.json"))
        for f in refs:
            d = load(f) or {}
            self.out(f"  {f.name}: RCWA reference at order {d.get('order', NA)}")
        self.convergence_per_pol(refs)

    def convergence_per_pol(self, refs):
        """Target efficiency of the nominal design per polarization at every Fourier order available in the run
        (summary.json and every rcwa_ref*.json). A polarization-averaged rel_diff can hide one polarization that
        is still moving with the order."""
        port, tgt = self.targets()
        table = {}   # (M, N) -> {pol: eff}

        def add(order, pols):
            if not order or not pols:
                return
            key = tuple(int(x) for x in order)
            vals = {}
            for p, d in pols.items():
                side = (d or {}).get(port) or {}
                v = [eff(side.get(o)) for o in tgt]
                if v and all(isinstance(x, (int, float)) for x in v):
                    vals[p] = sum(v)
            if vals:
                table.setdefault(key, {}).update(vals)

        oa = (self.summ or {}).get("order_analysis_binary")
        if oa:
            add(oa[0].get("fourier_order"), oa[0].get("pols"))
        for f in refs:
            d = load(f) or {}
            nom = (d.get("shifts") or {}).get("+0")
            add(d.get("order"), nom)
        if len(table) < 2:
            return
        orders = sorted(table, key=lambda k: (k[0] * k[1], k))
        self.out("  target efficiency per polarization vs order (nominal design):")
        for p in sorted({q for v in table.values() for q in v}):
            row = [(o, table[o][p]) for o in orders if p in table[o]]
            if len(row) < 2:
                continue
            self.out(f"    pol {p}: " + ", ".join(f"{o[0]}x{o[1]} {pct(v)}" for o, v in row))
            (o1, v1), (o2, v2) = row[-2], row[-1]
            rd = abs(v2 - v1) / max(abs(v2), 1e-12)
            st = "OK" if rd <= 0.02 else "CHECK: still changing between the two highest orders -> raise the order"
            self.out(f"    pol {p}: {o1[0]}x{o1[1]} -> {o2[0]}x{o2[1]} rel_diff {pct(rd, 2)}  {st}")
            if oa:
                so = tuple(int(x) for x in oa[0].get("fourier_order", ()))
                if so in table and p in table[so] and so != o2:
                    d_pts = 100 * (table[so][p] - v2)
                    if abs(d_pts) >= 1.0:
                        self.out(f"    pol {p}: summary.json ({so[0]}x{so[1]}) differs from the highest order by "
                                 f"{d_pts:+.1f} points: quote the higher-order value")

    def binarization(self):
        self.out("\n3. Binarization:")
        s = self.summ
        if not s:
            self.out(f"  {NA} (a supercell is assembled from binary atoms)")
            self.row["grayness"] = NA
            return
        ff, fb, g = s.get("fom_final"), s.get("fom_binary"), s.get("grayness")
        d = abs(ff - fb) if ff is not None and fb is not None else None
        self.out(f"  fom_final {ff:.4f} | fom_binary {fb:.4f} | difference {d:.4f} | grayness {g:.4f}  "
                 f"{'OK' if d is not None and d < 0.01 and g is not None and g < 0.01 else 'CHECK'}")
        self.row["grayness"] = f"{g:.4f}" if g is not None else NA

    def robustness(self):
        tol, why = self.tolerance()
        self.out(f"\n4. Fabrication robustness (tolerance ±{tol:g} nm: {why}):")
        table = {}
        per_pol = {}
        src = None
        if self.summ and self.summ.get("robustness_binary"):
            src = "summary.json robustness_binary"
            for k, v in self.summ["robustness_binary"].items():
                table[shift_nm(k)] = v.get("fom_binary")
        elif self.sc and self.sc.get("shifts"):
            src = "supercell.json shifts (eta_plus1_mean)"
            for k, v in self.sc["shifts"].items():
                s = shift_nm(k)
                table[s] = v.get("eta_plus1_mean")
                per_pol[s] = {p: x for p, x in v.get("per_pol", {}).items() if p.startswith("eff_in_")}
        if self.rob_eval and self.rob_eval.get("shifts"):
            ev = {shift_nm(k): v.get("fom") for k, v in self.rob_eval["shifts"].items()}
            self.out(f"  robustness_eval.json (evaluate.py, order {self.rob_eval.get('order')}): "
                     + ", ".join(f"{s:+g} nm {x:.4f}" for s, x in sorted(ev.items())))
            opt_order = (self.cfg or {}).get("order")
            if not table:
                table, src = ev, "robustness_eval.json"
            elif not per_pol and opt_order and self.rob_eval.get("order") and \
                    list(self.rob_eval["order"]) != list(opt_order):
                # robustness_binary is computed at the optimization order; evaluate.py at the verification order,
                # which is the better estimate when the two disagree
                tol0, _ = self.tolerance()
                old_in = {s_: x for s_, x in table.items() if abs(s_) <= tol0 + 1e-9}
                if old_in:
                    w0 = min(old_in, key=old_in.get)
                    self.out(f"  summary.json robustness_binary (optimization order {opt_order}): worst within "
                             f"±{tol0:g} nm {pct(old_in[w0])} at {w0:+g} nm, superseded by the verification order below")
                table = ev
                src = (f"robustness_eval.json (verification order {self.rob_eval.get('order')}, "
                       f"preferred over robustness_binary at the optimization order {opt_order})")
        if not table:
            self.out(f"  {NA}: no robustness data. The worst case is unknown: this design cannot be ranked first;"
                     " evaluate it first (list line: evaluate.py <run name>).")
            self.row.update(nominal=self.nominal_fallback(), worst=NA)
            return
        self.out(f"  source: {src}")
        self.out("  " + ", ".join(f"{s:+g} nm {x:.4f}" for s, x in sorted(table.items())))
        nominal = table.get(0.0)
        inside = {s: x for s, x in table.items() if abs(s) <= tol + 1e-9}
        missing = [s for s in (-tol, -tol / 2, tol / 2, tol) if not any(abs(s - t) < 1e-9 for t in table)]
        ws = min(inside, key=inside.get)
        wall = min(table, key=table.get)
        if nominal:
            d_pts = 100 * (inside[ws] - nominal)
            rel = f"{d_pts:+.1f} points, {100 * (inside[ws] - nominal) / nominal:+.1f} % relative"
        else:
            rel = "nominal " + NA
        self.out(f"  nominal {pct(nominal)} | worst within ±{tol:g} nm: {pct(inside[ws])} at {ws:+g} nm "
                 f"({rel}) | worst over all shifts: {pct(table[wall])} at {wall:+g} nm")
        if missing:
            self.out(f"  shifts not evaluated within the tolerance: {', '.join(f'{s:+g} nm' for s in missing)}")
        if per_pol:
            for p in sorted({k for d in per_pol.values() for k in d}):
                vals = {s: d[p] for s, d in per_pol.items() if p in d and abs(s) <= tol + 1e-9}
                w = min(vals, key=vals.get)
                self.out(f"  {p.replace('eff_in_', 'pol ')}: nominal {pct(per_pol.get(0.0, {}).get(p))}, "
                         f"worst within tolerance {pct(vals[w])} at {w:+g} nm")
        else:
            self.out(f"  per-polarization worst case: {NA} (only the polarization-averaged FoM is stored)")
        self.row.update(nominal=pct(nominal), worst=f"{pct(inside[ws])} ({ws:+g} nm)")

    def nominal_fallback(self):
        if self.summ and self.summ.get("fom_binary") is not None:
            return pct(self.summ["fom_binary"])
        return NA

    def features(self):
        self.out("\n5. Feature size (values are already percentages of the solid / void area):")
        fs = (self.summ or {}).get("feature_size") or (self.rob_eval or {}).get("features")
        if not fs:
            self.out(f"  {NA}")
            self.row["features<30nm"] = NA
            return
        for k, v in fs.items():
            self.out(f"  features {k}: solid {v.get('solid_%')} %, void {v.get('void_%')} %")
        v30 = fs.get("<30nm", {})
        self.row["features<30nm"] = f"{v30.get('solid_%')} % / {v30.get('void_%')} %"
        self.out("  compare with the lithography limit of the process (bridges = solid, gaps = void)")

    def losses(self):
        port, tg = self.targets()
        self.out(f"\n6. Where the power goes (target: {port} orders {tg}; all other propagating orders, T and R):")
        oa = self.order_analysis()
        if not oa:
            self.out(f"  {NA}")
            return
        for blk in oa:
            for p, pv in blk["pols"].items():
                target = sum(eff(pv.get(port, {}).get(o, 0)) or 0 for o in tg)
                others = [(f"T({o})", eff(v)) for o, v in pv.get("T", {}).items() if not (port == "T" and o in tg)]
                others += [(f"R({o})", eff(v)) for o, v in pv.get("R", {}).items() if not (port == "R" and o in tg)]
                others.sort(key=lambda kv: -(kv[1] or 0))
                self.out(f"  {blk.get('wavelength_nm')} nm pol {p}: target {pct(target)} | T_total {pct(pv.get('T_total'))} | "
                         f"R_total {pct(pv.get('R_total'))} | largest other orders: "
                         + ", ".join(f"{n} {pct(x, 2)}" for n, x in others[:4]))

    def library_gap(self):
        if not self.sc:
            return
        lib = self.sc.get("library_prediction_eta_plus1")
        nom = (self.sc.get("shifts", {}).get("+0nm") or {}).get("eta_plus1_mean")
        self.out("\n7. Library prediction vs full-supercell RCWA (supercell.json):")
        if lib is None or nom is None:
            self.out(f"  {NA}")
            return
        self.out(f"  library prediction {pct(lib)} (estimate from independent atoms, NOT a result) | "
                 f"supercell RCWA {pct(nom)} | gap {pct(nom - lib)}: near-field coupling between neighbouring atoms")

    def validation(self):
        self.out("\n9. Cross-solver validation (AGENTS.md §4.C):")
        val = load(self.path / "validation.json")
        meep = sorted(self.path.glob("meep_res*.json"))
        if val:
            v = val.get("verdict") or val.get("summary") or "present"
            self.out(f"  validation.json: {v}")
        for f in meep:
            d = load(f) or {}
            parts = []
            for p, pv in (d.get("pols") or {}).items():
                e = eff((pv.get("orders") or {}).get("1,0"))
                if e is not None:
                    parts.append(f"pol {p} T(1,0) {pct(e)}")
            self.out(f"  {f.name} (resolution {d.get('resolution', NA)}): " + (", ".join(parts) or "see file"))
        if not val and not meep:
            self.out(f"  none: no validation verdict, so the design is not final (§3.9); plan one with validation/validate.py plan")
        self.row["validation"] = "verdict" if val else (f"{len(meep)} Meep file(s), no verdict" if meep else "none")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not args:
        print(__doc__)
        sys.exit(1)
    runs = [Run(a) for a in args]
    for r in runs:
        r.analyse()
        print("\n".join(r.lines))
        print()
    if len(runs) > 1:
        cols = ["run", "nominal", "worst", "rel_diff", "grayness", "features<30nm", "validation"]
        print("## Comparison (rank by the worst case within the tolerance, not by the nominal value)")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in runs:
            print("| " + " | ".join(str(r.row.get(c, NA)) for c in cols) + " |")


if __name__ == "__main__":
    main()
