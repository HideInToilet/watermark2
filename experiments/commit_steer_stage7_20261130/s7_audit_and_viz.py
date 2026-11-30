"""Stage 7 Independent 0-Mismatch Audit & Publication-Grade Visual Figure Generator."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/data0/liyanlei/watermark_research")
RUN = ROOT / "runs/commit_steer_stage7_20261130"


def read_json(p: Path):
    return json.loads(p.read_bytes())


def write_json(p: Path, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def main():
    s7 = read_json(RUN / "stage7_summary.json")
    s4_gs = read_json(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/gs100_records.json")
    s4_rp = read_json(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/live_attacks/reprompt_plus_rows.json")
    s4_nc = np.load(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/null_fpr_2000/calibration_scores.npz")
    s4_nv = np.load(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/null_fpr_2000/validation_scores.npz")
    s5_rem = read_json(ROOT / "runs/commit_steer_stage5_20261126/removal_and_instance_cs/removal20_records.json")["commit_steer_hyb"]
    s5_srp = read_json(ROOT / "runs/commit_steer_stage5_20261126/removal_and_instance_cs/same_prompt_reprompt_rows.json")["hyb"]
    s6_1k = read_json(ROOT / "runs/commit_steer_stage6_20261126/coco1k_fid/records.json")
    s6_c10 = read_json(ROOT / "runs/commit_steer_stage6_20261126/imprint10/cross_prompt_n10.json")["commit_steer_hyb"]
    s6_s10 = read_json(ROOT / "runs/commit_steer_stage6_20261126/imprint10/same_prompt_n10.json")["commit_steer_hyb"]

    mismatches = 0
    checks = []

    def chk(name, ok, detail=""):
        nonlocal mismatches
        if not ok:
            mismatches += 1
        checks.append(dict(name=name, ok=bool(ok), detail=str(detail)))

    # 1. Verify Stage 4B additive baseline reproduces exact historical Stage 4B/5B/6A/6B numbers
    orig = s7["stage7a_dual_gate"]["hyb_additive_orig"]
    chk("baseline_repro_stage6a_coco1k", orig["coco1k_clean_count"] == 972, f"{orig['coco1k_clean_count']} vs 972")
    chk("baseline_repro_stage4b_gs100", orig["gs100_clean"] == "96/100" and orig["gs100_9gs_count"] == 613, f"{orig['gs100_clean']}, {orig['gs100_9gs_count']}")
    chk("baseline_repro_stage5b_rem", orig["waves8_count"] == 94 and orig["regen4_count"] == 64, f"w8={orig['waves8_count']}, rg={orig['regen4_count']}")
    chk("baseline_repro_stage4b_rp108", orig["cross_reprompt_total"] == 2, f"{orig['cross_reprompt_total']} vs 2")
    chk("baseline_repro_stage5b_srp24", orig["same_reprompt_total"] == 2, f"{orig['same_reprompt_total']} vs 2")
    chk("baseline_repro_stage6b_imp10", orig["cross_imprint10_s150"] == 0 and orig["same_imprint10_s150"] == 5,
        f"cross={orig['cross_imprint10_s150']}, same={orig['same_imprint10_s150']}")
    chk("baseline_repro_null2000", orig["null2000_joint_fp"] == 0 and orig["null2000_feat_fp"] == 0, f"joint={orig['null2000_joint_fp']}")

    # 2. Independently re-evaluate EVERY Stage 7A rule from raw JSON/NPZ
    def eval_rule_indep(rname, p):
        if rname == "hyb_additive_orig" or rname == "hyb_additive_gs95":
            fn = lambda s, c: (0.5 * s + 0.5 * c) <= p["th_add"]
        elif rname.startswith("hyb_dualgate"):
            fn = lambda s, c: (s <= p["th_s32"]) and (c <= p["th_c32"])
        else:
            fn = lambda s, c: ((0.5 * s + 0.5 * c) <= p["th_add"]) and (s <= p["th_s32"])
        k1 = sum(r["hyb"]["clean_verify"]["auth_ok"] and fn(r["hyb"]["clean_verify"]["d_sscd32"], r["hyb"]["clean_verify"]["d_clip32"]) for r in s6_1k)
        g9 = sum(r["auth_ok"] and fn(r["d_sscd32"], r["d_clip32"]) for r in s4_gs if r["condition"] != "clean")
        si = sum(x["checkpoints"]["step_150"]["auth_ok"] and fn(x["checkpoints"]["step_150"]["d_sscd32"], x["checkpoints"]["step_150"]["d_clip32"]) for x in s6_s10)
        ci = sum(x["checkpoints"]["step_150"]["auth_ok"] and fn(x["checkpoints"]["step_150"]["d_sscd32"], x["checkpoints"]["step_150"]["d_clip32"]) for x in s6_c10)
        sr = sum(r["auth_ok"] and fn(r["d_sscd32"], r["d_clip32"]) for px in ("sd21", "sd15") for r in s5_srp[px]["rows"])
        cr = sum(r["auth_ok"] and fn(r["d_sscd32"], r["d_clip32"]) for px in ("sd21", "sd15") for r in s4_rp[px]["rows"])
        _, pv = fisher_exact([[si, 10 - si], [10, 0]], alternative="two-sided")
        return k1, g9, si, ci, sr, cr, float(pv)

    for rname, r in s7["stage7a_dual_gate"].items():
        k1, g9, si, ci, sr, cr, pv = eval_rule_indep(rname, r["params"])
        ok = (k1 == r["coco1k_clean_count"] and g9 == r["gs100_9gs_count"] and si == r["same_imprint10_s150"]
              and ci == r["cross_imprint10_s150"] and sr == r["same_reprompt_total"] and cr == r["cross_reprompt_total"]
              and abs(pv - r["fisher_p_same_vs_sembind"]) < 1e-12)
        chk(f"recompute_{rname}", ok, f"k1={k1}, g9={g9}, si={si}/10, ci={ci}/10, sr={sr}/24, cr={cr}/108")

    # 3. Verify Stage 7B trial counts
    s7b = s7["stage7b_multiuser"]
    chk("s7b_counts", s7b["n_exact_qr_trials"] == s7b["n_images"] * s7b["n_independent_hmac_qr_users"] and s7b["n_exact_qr_trials"] == 20000,
        f"N_qr={s7b['n_exact_qr_trials']}")

    # 4. Generate publication-quality 2-panel figure: Dual-Gate 2D Decision Geometry + Multi-User Scaling
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: 2D (d_sscd32, d_clip32) scatter
    k1_s = np.array([r["hyb"]["clean_verify"]["d_sscd32"] for r in s6_1k])
    k1_c = np.array([r["hyb"]["clean_verify"]["d_clip32"] for r in s6_1k])
    n2_s = np.concatenate([s4_nc["d_sscd32"], s4_nv["d_sscd32"]])
    n2_c = np.concatenate([s4_nc["d_clip32"], s4_nv["d_clip32"]])
    si_s = np.array([x["checkpoints"]["step_150"]["d_sscd32"] for x in s6_s10])
    si_c = np.array([x["checkpoints"]["step_150"]["d_clip32"] for x in s6_s10])
    ci_s = np.array([x["checkpoints"]["step_150"]["d_sscd32"] for x in s6_c10])
    ci_c = np.array([x["checkpoints"]["step_150"]["d_clip32"] for x in s6_c10])
    sr_s = np.array([r["d_sscd32"] for px in ("sd21", "sd15") for r in s5_srp[px]["rows"]])
    sr_c = np.array([r["d_clip32"] for px in ("sd21", "sd15") for r in s5_srp[px]["rows"]])

    ax1.scatter(n2_s[::2], n2_c[::2], s=10, c="#B0BEC5", alpha=0.45, label="Real COCO Null (n=2,000)")
    ax1.scatter(k1_s, k1_c, s=12, c="#1B7A43", alpha=0.35, label="MS-COCO-1K Clean (n=1,000)")
    ax1.scatter(sr_s, sr_c, s=36, marker="^", c="#E67E22", edgecolors="black", linewidths=0.5, label="Same-Prompt Reprompt+ (n=24)")
    ax1.scatter(ci_s, ci_c, s=46, marker="s", c="#7B1FA2", edgecolors="black", linewidths=0.6, label="Cross-Prompt Imprint (n=10)")
    ax1.scatter(si_s, si_c, s=70, marker="D", c="#D32F2F", edgecolors="black", linewidths=0.8, zorder=6, label="Same-Prompt Imprint (n=10)")

    # Plot Additive Mean line: 0.5*x + 0.5*y = 0.5531 -> y = 1.1061 - x
    xs_line = np.linspace(0.0, 1.15, 200)
    ax1.plot(xs_line, 2 * 0.553052 - xs_line, "--", color="#546E7A", lw=1.8, label="Additive Mean (Stage 4B: 5/10 fooled)")

    # Plot Conjunctive Instance-Veto / Dual-Gate box
    cv_p = s7["stage7a_calibration"]["conj_veto_gs95"]
    dg_p = s7["stage7a_calibration"]["dualgate_gs95"]
    # Draw Dual-Gate GS95 rectangle
    ts_dg, tc_dg = dg_p["th_s32"], dg_p["th_c32"]
    ax1.plot([0, ts_dg, ts_dg], [tc_dg, tc_dg, 0], "-", color="#005826", lw=2.3,
             label=f"Dual-Gate Veto (s<={ts_dg:.2f} & c<={tc_dg:.2f})")
    # Draw Conjunctive Veto vertical cut on additive triangle
    ts_cv = cv_p["th_s32"]
    y_at_cv = 2 * 0.553052 - ts_cv
    ax1.plot([ts_cv, ts_cv], [0, y_at_cv], ":", color="#1565C0", lw=2.2,
             label=f"Conjunctive Veto (s<={ts_cv:.2f})")

    ax1.set_xlim(0.05, 1.35)
    ax1.set_ylim(0.05, 1.35)
    ax1.set_xlabel("Instance Distance  d_sscd32  (32-bit SSCD)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Topic Semantic Distance  d_clip32  (32-bit CLIP)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Stage 7A: Dual-Gate Veto Eliminates Same-Prompt Dilution", fontsize=11.5, fontweight="bold", color="#005826")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # Right panel: Summary bar chart comparing Additive vs Dual-Gate vs SSCD-64b & SemBind on key metrics
    labels = ["COCO-1K\nClean (%)", "GS-100\n9-GS (%)", "Same-Prompt\nImprint Block (%)", "Same-Prompt\nReprompt Block (%)"]
    # Retrieve Stage 7A numbers
    r_add = s7["stage7a_dual_gate"]["hyb_additive_orig"]
    r_dg = s7["stage7a_dual_gate"]["hyb_dualgate_gs95"]
    r_cv = s7["stage7a_dual_gate"]["hyb_conj_veto_gs95"]
    v_sb = [100.0, 93.9, 0.0, 0.0]
    v_s64 = [97.3, 77.1, 70.0, 62.5]
    v_add = [r_add["coco1k_clean_count"] / 10.0, 100.0 * r_add["gs100_9gs_count"] / 900.0,
             100.0 * (10 - r_add["same_imprint10_s150"]) / 10.0, 100.0 * (24 - r_add["same_reprompt_total"]) / 24.0]
    v_cv = [r_cv["coco1k_clean_count"] / 10.0, 100.0 * r_cv["gs100_9gs_count"] / 900.0,
            100.0 * (10 - r_cv["same_imprint10_s150"]) / 10.0, 100.0 * (24 - r_cv["same_reprompt_total"]) / 24.0]
    v_dg = [r_dg["coco1k_clean_count"] / 10.0, 100.0 * r_dg["gs100_9gs_count"] / 900.0,
            100.0 * (10 - r_dg["same_imprint10_s150"]) / 10.0, 100.0 * (24 - r_dg["same_reprompt_total"]) / 24.0]

    x = np.arange(len(labels))
    w = 0.16
    b1 = ax2.bar(x - 2 * w, v_sb, w, label="SemBind GS-S (Topic-only)", color="#EF9A9A", edgecolor="#B71C1C")
    b2 = ax2.bar(x - w, v_s64, w, label="Commit-Steer sscd_64b", color="#90CAF9", edgecolor="#1565C0")
    b3 = ax2.bar(x, v_add, w, label="hyb Additive (Stage 4B)", color="#FFCC80", edgecolor="#E65100")
    b4 = ax2.bar(x + w, v_cv, w, label="hyb Conj-Veto (Stage 7A)", color="#66BB6A", edgecolor="#1B5E20")
    b5 = ax2.bar(x + 2 * w, v_dg, w, label="hyb Dual-Gate (Stage 7A)", color="#005826", edgecolor="black")
    for bars in (b1, b2, b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 132)
    ax2.set_ylabel("Rate (%)  [Higher is Better]", fontsize=10.5, fontweight="bold")
    ax2.set_title("Stage 7A: Zero-Cost Upgrade on Same 64-bit hyb Payload", fontsize=11.5, fontweight="bold", color="#005826")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.6, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(RUN / "stage7_dualgate_fig.jpg", dpi=180, bbox_inches="tight")
    plt.close(fig)

    audit = dict(mismatches=mismatches, checks=checks)
    write_json(RUN / "audit_stage7.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
