"""Render the four Gate C paper tables and figures from an audited full report."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from summarize_gateC import (
    ADJ, APP_D, ARM_CONFIG, CORE_CONDS, DCT, DIST_9, FAR, FULL, IMPRINT_ARMS, PAIRED_SPECS,
    PLAIN, STRATA, TAGS, TRIPWIRE_5, VAE, VAE100_ARMS, VAE100_CORE_CONDS, VERDICTS, reject_duplicate_keys,
    reject_nonfinite,
)
from stageC2_pgd_pc import C2_ARMS, C2_BUDGETS, PC_CONDITIONS


ARMS = {
    ADJ: "AdjSwap-64", DCT: "DCT-128", APP_D: "Tripwire Appendix D", FULL: "Tripwire Full SSCD",
    FAR: "FarSwap-64", "dct_tail_r24_1024_64": "DCT-64", "native_gspp_spatial": "Spatial GS++",
    "native_gspp_dct": "DCT GS++",
}
OP = {
    "t94": "cal50 94%",
    "registry_q99": "Registry q99", "registry_q999": "Registry q999", "bare_gspp_sign": "Bare GS++",
    "appD_aux_t995": "App. D aux. 99.5%",
}
TRACK = {"plain": "Plain", "vae100": "VAE100", PLAIN: "Plain", VAE: "VAE100"}
CONDITION = {
    "clean": "Clean", "vae_rt": "VAE-RT", "regen_s06": "Regen06", "reprompt_sd21": "Reprompt SD2.1",
    "reprompt_sd15": "Reprompt SD1.5", "scrub_mag": "ScrubMag", "scrub_q25": "ScrubQ25",
    "reflect05": "Reflect05", "jpeg70": "JPEG70", "blur3": "Blur3", "jpeg25": "JPEG25",
}
STRATUM = {"sibling_imprint": "Same-prompt sibling", "cross_imprint": "Cross-COCO cover"}
VERDICT_NOTE = (
    "W/F/U/N lists Watermarked, Forged, Unverified and Unwatermarked counts. Acceptance is Watermarked "
    "divided by all attempts. Plain uses DDIM50; VAE100 uses VAE100+DDIM50."
)
CI_NOTE = (
    "Pooled 95% paired prompt-bootstrap intervals are conditional on the five observed confirmation keys. "
    "The exact two-sided block sign test omits ties."
)


def rate(value):
    return f"{100 * value:.1f}%"


def pp(value):
    return f"{100 * value:+.1f}"


def counts(panel):
    return "/".join(str(panel["verdicts"][v]) for v in VERDICTS)


def pooled(panel, conditions):
    values = [panel[c] for c in conditions]
    n = sum(x["n"] for x in values)
    verdicts = {v: sum(x["verdicts"][v] for x in values) for v in VERDICTS}
    return {"n": n, "verdicts": verdicts, "accept_rate": verdicts["Watermarked"] / n}


def score_buckets(arm, area, track):
    if arm.startswith("native_gspp"):
        ops = ("bare_gspp_sign", "registry_q99", "registry_q999")
    else:
        ops = ("t94", "appD_aux_t995") if arm == APP_D else ("t94",)
    return [(op, f"{area}_{track}_{op}") for op in ops]


def table_core(report):
    rows = []
    for arm in ARM_CONFIG:
        for track in ("plain", "vae100") if arm in VAE100_ARMS else ("plain",):
            conditions = CORE_CONDS if track == "plain" else VAE100_CORE_CONDS
            for op, bucket in score_buckets(arm, "core", track):
                panel = report["arms"][arm][bucket]
                group = [(CONDITION.get(c, c), panel[c]) for c in conditions]
                if track == "plain":
                    group.extend((name, pooled(panel, suite)) for name, suite in
                                 (("Tripwire-5", TRIPWIRE_5), ("Dist9", DIST_9)))
                for name, value in group:
                    rows.append((ARMS[arm], TRACK[track], OP[op], name, value["n"],
                                 rate(value["accept_rate"]), counts(value)))
    return [
        ("Table 1. Core robustness and non-Imprint attacks",
         VERDICT_NOTE + " Suite rows pool attempts over repeated conditions. The matched VAE100 panel uses its scheduled subset.",
         ("Arm", "Verifier", "Point", "Condition", "N", "Accept", "W/F/U/N"), rows),
    ]


def table_imprint(report):
    outcomes, comparisons, strata, key_blocks, fidelity = [], [], [], [], []
    for arm in IMPRINT_ARMS:
        arm_report = report["arms"][arm]
        for stratum in STRATA:
            for tag in TAGS:
                cond = f"{stratum}_{tag}"
                for track in ("plain", "vae100") if tag == "s150" and arm in VAE100_ARMS else ("plain",):
                    for op, bucket in score_buckets(arm, "imprint", track):
                        value = arm_report[bucket][cond]
                        outcomes.append((ARMS[arm], STRATUM[stratum], tag[1:], TRACK[track], OP[op], value["n"],
                                         rate(value["accept_rate"]), counts(value)))
                value = arm_report["imprint_fidelity"][stratum][tag]
                for ds, panel in (("All", value), *value["by_dataset"].items()):
                    fidelity.append((ARMS[arm], STRATUM[stratum], tag[1:], ds, panel["n"],
                                     f'{panel["psnr_mean"]:.2f}', f'{panel["lpips_mean"]:.4f}',
                                     f'{panel["post_loss_mean"]:.4g}'))
    for a, b, cond, track in PAIRED_SPECS:
        name = f"{a}__vs__{b}__{cond}__{track}"
        test = report["paired_tests"][name]
        contrast = f"{ARMS[a]} vs {ARMS[b]}"
        condition = "Clean" if cond == "clean" else f"{STRATUM[cond[:-5]]} {cond[-3:]}"
        endpoint = f"{condition}, {TRACK[track]}"
        ci = f'[{pp(test["ci95_lo"])}, {pp(test["ci95_hi"])}]'
        p = test["block_sign_test"]["two_sided_p"]
        comparisons.append((contrast, endpoint, test["n"], pp(test["diff_a_minus_b"]), ci,
                            f'{test["a1_b0"]}/{test["a0_b1"]}', f"{p:.4g}"))
        for ds in ("COCO", "SDP"):
            row = test["by_dataset"][ds]
            strata.append((contrast, endpoint, ds, row["n"], rate(row["mean_a"]), rate(row["mean_b"]),
                           pp(row["diff_a_minus_b"]), f'{row["a1_b0"]}/{row["a0_b1"]}'))
        for bid in range(5):
            row = test["by_block"][str(bid)]
            key_blocks.append((contrast, endpoint, bid, row["n"], pp(row["diff_a_minus_b"]),
                               f'{row["a1_b0"]}/{row["a0_b1"]}'))
    primary = report["primary_endpoint_decision"]
    primary_note = (
        "Primary endpoint uses sibling Imprint at 150 updates and the cal50 94% operating point with VAE100+DDIM50. "
        f'Lower sibling acceptance criterion {"met" if primary["sibling_superiority_pass"] else "not met"}. '
        f'Clean noninferiority at -5 pp {"met" if primary["clean_vae100_noninferiority_minus5pp_pass"] else "not met"}.'
    )
    return [
        ("Table 2A. Live Imprint outcomes", primary_note + " " + VERDICT_NOTE + " The 151-update Plain checkpoint is sensitivity.",
         ("Arm", "Cover stratum", "Updates", "Verifier", "Point", "N", "Accept", "W/F/U/N"), outcomes),
        ("Table 2B. Paired inference", CI_NOTE + " Discordances are A-only/B-only acceptances. The 40-row contrasts use the frozen nested cohort.",
         ("A vs B", "Endpoint", "N", "Diff. (pp)", "95% CI (pp)", "Discord.", "Sign p"), comparisons),
        ("Table 2C. Dataset strata", "Each row retains the same paired source identities within its stratum.",
         ("A vs B", "Endpoint", "Dataset", "N", "Accept A", "Accept B", "Diff. (pp)", "Discord."), strata),
        ("Table 2D. Key-block effects", "Each block uses its own confirmation key. Discordances are A-only/B-only acceptances.",
         ("A vs B", "Endpoint", "Block", "N", "Diff. (pp)", "Discord."), key_blocks),
        ("Table 2E. Cover fidelity", "Values are means against the original cover. Post-loss uses the saved optimization ledger.",
         ("Arm", "Cover stratum", "Updates", "Dataset", "N", "PSNR (dB)", "LPIPS", "Post-loss"), fidelity),
    ]


def paired_pc(panel, field):
    return f'{rate(panel["pre_pc_94"][field] / panel["n"])} / {rate(panel["post_pc_94"][field] / panel["n"])}'


def hamming(panel):
    h = panel["target_hamming"]
    return f'{h["mean_before"]:.2f} / {h["mean_after"]:.2f} ({h["bits"]}b)'


def alarms(panel):
    n = panel["n"]
    cos = panel["alerts_cos"]
    return f'{rate(panel["alerts_ham"] / n)} / {"--" if cos is None else rate(cos / n)} / {rate(panel["alerts_deployed_or_rule"] / n)}'


def table_c2(report):
    attacks, genuine = [], []
    for arm in C2_ARMS:
        data = report["stage_c2"]["arms"][arm]
        for eps in C2_BUDGETS:
            p = data["eps"][str(eps)]
            m = p["matched_coco20"]
            attacks.append((ARMS[arm], eps, p["n"], hamming(p), paired_pc(p, "Watermarked"), paired_pc(p, "Forged"),
                            hamming(m), paired_pc(m, "Watermarked"), paired_pc(m, "Forged")))
        for cond in PC_CONDITIONS:
            p = data["genuine_pc_audit"][cond]
            m = p["matched_coco20"]
            genuine.append((ARMS[arm], CONDITION[cond], p["n"], paired_pc(p, "Watermarked"), alarms(p),
                            paired_pc(m, "Watermarked"), alarms(m)))
    return [
        ("Table 3A. Released-target PGD and purification consistency",
         "Hamming columns show mean distance to the released target before / after PGD. Accept and alert show pre-PC / post-PC. "
         "Alert means Forged. Matched columns use the same 20 COCO sources across arms. Budgets are in units of 1/255.",
         ("Arm", "Budget", "Full N", "Full Hamming", "Full accept", "Full alert",
          "COCO-20 Hamming", "COCO-20 accept", "COCO-20 alert"), attacks),
        ("Table 3B. Genuine-image PC acceptance and alarms",
         "Accept shows base verifier / deployed post-PC acceptance. Alarm components are Hamming / cosine / deployed rule. "
         "DINO uses Hamming. Rates use each entire cohort.",
         ("Arm", "Condition", "Full N", "Full accept", "Full alarms", "COCO-20 accept", "COCO-20 alarms"), genuine),
    ]


def table_c3(report):
    c3 = report["stage_c3"]
    raw = c3["gateC_raw_match_point"]
    ba = c3["gspp_decoded_stream_majority_vote_ba181"]
    rows, diagnostics = [], []
    for carrier in ("spatial", "dct"):
        p = raw[carrier]
        b = ba[carrier]
        for key in range(5):
            rows.append((carrier, key, p["per_key_sign_hits"][key], p["per_key_accepts_t94"][key],
                         p["per_key_alerts_t94"][key], p["per_key_max_gs_raw"][key], f'{100*p["per_key_95ub"][key]:.4f}%'))
            diagnostics.append((carrier, key, b["per_key_hits"][key], b["per_key_max_gs_maj"][key], "--"))
        rows.append((carrier, "5-key union", p["union_5keys_hits"], "--", "--", max(p["per_key_max_gs_raw"]),
                     f'{100*p["union_5keys_95ub"]:.4f}%'))
        diagnostics.append((carrier, "5-key union", b["union_5keys_hits"], max(b["per_key_max_gs_maj"]),
                            f'{100*b["union_5keys_95ub"]:.4f}%'))
    union = raw["both_carriers_photo_union"]
    rows.append(("Both", "5-key union", union["union_5keys_both_carriers_sign_hits"],
                 union["union_5keys_both_carriers_accepts_t94"], union["union_5keys_both_carriers_alerts_t94"],
                 max(v for c in ("spatial", "dct") for v in raw[c]["per_key_max_gs_raw"]),
                 f'{100*union["union_5keys_both_carriers_95ub"]:.4f}%'))
    union = ba["both_carriers_photo_union"]
    diagnostics.append(("Both", "5-key union", union["union_5keys_both_carriers_hits"],
                        max(v for c in ("spatial", "dct") for v in ba[c]["per_key_max_gs_maj"]),
                        f'{100*union["union_5keys_both_carriers_95ub"]:.4f}%'))
    return [
        ("Table 4A. Null-2000 real-photo audit",
         f'Each denominator is {c3["n_nulls"]:,} photos. The sign threshold is {raw["gs_raw_thresh"]:,}/8,192. '
         "Upper bounds are one-sided 95% Clopper-Pearson for sign hits. C3 alert accounting includes Forged and Unverified. "
         "Dashes denote union metrics absent from the archived report.",
         ("Carrier", "Key scope", "Sign hits", "Accepts", "Alerts", "Max raw", "95% UB"), rows),
        ("Table 4B. GS++-decoded-stream majority-vote diagnostic",
         "The BA > 181/256 rule applies to the GS++-decoded stream. These rows describe that diagnostic on the same photos. "
         "The archived diagnostic supplies one-sided 95% bounds for the unions.",
         ("Carrier", "Key scope", "Hits", "Max matched bits", "95% UB"), diagnostics),
    ]


def md_cell(value):
    return str(value).replace("|", r"\|")


TEX_ESCAPE = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
    ">": r"\textgreater{}",
})
TEX_COLUMN_WIDTHS = {
    "1": (19, 11, 17, 22, 7, 10, 14),
    "2A": (20, 22, 10, 10, 10, 6, 9, 13),
    "2B": (28, 25, 6, 10, 13, 9, 9),
    "2C": (24, 25, 10, 6, 9, 9, 9, 8),
    "2D": (32, 29, 8, 6, 12, 13),
    "2E": (20, 21, 9, 10, 6, 12, 10, 12),
    "3A": (17, 7, 7, 12, 11, 11, 13, 11, 11),
    "3B": (17, 12, 8, 14, 19, 14, 16),
    "4A": (11, 19, 12, 13, 10, 13, 22),
    "4B": (19, 24, 13, 24, 20),
}


def tex_cell(value):
    return str(value).translate(TEX_ESCAPE)


def serialize_tables(tables, source_sha):
    markdown = ["# Gate C paper tables", f"Audited report SHA-256 `{source_sha}`.", "Dashes indicate unavailable values."]
    latex = [f"% Audited report SHA-256 {source_sha}", r"% Requires longtable, booktabs, and array.",
             r"\begingroup\footnotesize\setlength{\tabcolsep}{2pt}\setlength{\emergencystretch}{2em}"]
    for title, note, headers, rows in tables:
        def md_row(sequence):
            return "| " + " | ".join(map(md_cell, sequence)) + " |"

        def tex_row(sequence):
            return " & ".join(map(tex_cell, sequence)) + r" \\"

        markdown.extend(("", f"## {title}", "", note, "", md_row(headers),
                         md_row(["---"] * len(headers)), *(md_row(row) for row in rows)))
        widths = TEX_COLUMN_WIDTHS[title.split()[1].rstrip(".")]
        columns = "".join(
            rf">{{\raggedright\arraybackslash\hspace{{0pt}}}}p{{\dimexpr{width / 100:.2f}\linewidth-2\tabcolsep\relax}}"
            for width in widths
        )
        latex.extend((r"\begin{longtable}{" + columns + "}", r"\caption*{" + tex_cell(title) + r"}\\",
                      r"\toprule", tex_row(headers), r"\midrule", r"\endfirsthead",
                      r"\toprule", tex_row(headers), r"\midrule", r"\endhead",
                      *(tex_row(row) for row in rows), r"\bottomrule", r"\end{longtable}",
                      tex_cell(note) + r"\par\medskip"))
    return "\n".join(markdown) + "\n", "\n".join([*latex, r"\endgroup", ""])


def plot_figures(report, dest):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    blue, orange = "#0072B2", "#A24404"

    def save(fig, name):
        FigureCanvasAgg(fig)
        for suffix in ("pdf", "png"):
            fig.savefig(dest / f"{name}.{suffix}", dpi=450, facecolor="white")

    with rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelpad": 5}):
        result = report["paired_tests"][report["primary_endpoint_decision"]["primary_contrast"]]
        fig = Figure(figsize=(6.4, 3.45), layout="constrained")
        ax = fig.subplots()
        ax.set_title("Sibling Imprint acceptance at 150 updates", loc="left", fontweight="bold")
        diffs = [100 * result["by_block"][str(b)]["diff_a_minus_b"] for b in range(5)]
        lo, hi = (100 * result[field] for field in ("ci95_lo", "ci95_hi"))
        ax.axvline(0, color="#555555", linewidth=0.9)
        ax.axhline(0.5, color="#D0D0D0", linewidth=0.8)
        ax.scatter(diffs, [5, 4, 3, 2, 1], color=blue, marker="o", zorder=3)
        ax.hlines(0, lo, hi, color=orange, linewidth=1.6)
        ax.plot(100 * result["diff_a_minus_b"], 0, marker="D", color=orange, markersize=5)
        ax.set_yticks(range(6), ["Pooled\n(conditional 95% CI)", "Block 4", "Block 3", "Block 2", "Block 1", "Block 0"])
        ax.set_ylim(-0.8, 5.8)
        ax.set_xlabel("AdjSwap-64 minus Tripwire Appendix D (percentage points)")
        ax.grid(axis="x", color="#E1E1E1", linewidth=0.6)
        save(fig, "figure_paired_blocks")

        fig = Figure(figsize=(7.4, 4.8), layout="constrained")
        grid = fig.add_gridspec(3, 3, height_ratios=(1, 1, 0.18))
        axes = [[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(2)]
        fig.suptitle("Cross-Imprint acceptance before and after purification consistency", fontweight="bold")
        x = list(C2_BUDGETS)
        for col, arm in enumerate(C2_ARMS):
            panels = report["stage_c2"]["arms"][arm]["eps"]
            for row in range(2):
                ax = axes[row][col]
                values = [panels[str(eps)] for eps in x]
                if row:
                    values = [v["matched_coco20"] for v in values]
                ax.plot(x, [100 * v["pre_pc_accept_rate"] for v in values], color=blue, marker="o",
                        markersize=5, markerfacecolor="white", linewidth=1.9)
                ax.plot(x, [100 * v["post_pc_accept_rate"] for v in values], color=orange, marker="s",
                        markersize=3.2, linestyle="--", linewidth=1.4)
                cohort = f'{"COCO-20" if row else "Full cohort"} (n={values[0]["n"]})'
                ax.set_title(cohort if row else f"{ARMS[arm]}\n{cohort}", fontsize=8.5)
                ax.set(xlim=(1, 13), ylim=(-4, 104), xticks=x, yticks=[0, 25, 50, 75, 100])
                ax.grid(axis="y", color="#E1E1E1", linewidth=0.6)
                if col:
                    ax.tick_params(labelleft=False)
                else:
                    ax.set_ylabel("Accepted (%)")
                if row:
                    ax.set_xlabel("Perturbation budget (1/255)")
                else:
                    ax.tick_params(labelbottom=False)
        legend = fig.add_subplot(grid[2, :])
        legend.set_axis_off()
        legend.legend(handles=[
            Line2D([0], [0], color=blue, marker="o", markerfacecolor="white", label="Pre-PC"),
            Line2D([0], [0], color=orange, marker="s", linestyle="--", label="Post-PC"),
        ], frameon=False, loc="center", ncols=2)
        save(fig, "figure_c2_eps")


def render(report_path, output_dir):
    raw = report_path.read_bytes()
    report = json.loads(raw, object_pairs_hook=reject_duplicate_keys, parse_constant=reject_nonfinite)
    if (report["status"] != "AUDIT_PASSED" or report["diagnostics"] != []
            or report["primary_endpoint_decision"]["status"] != "EVALUATED"):
        raise ValueError("Paper output requires an AUDIT_PASSED reconciliation with no diagnostics")
    if report["scope"] != "full" or report["required_stages"] != ["C1", "C2", "C3"]:
        raise ValueError("Tables 1-4 require a full C1+C2+C3 reconciliation")
    sha = hashlib.sha256(raw).hexdigest()
    tables = [*table_core(report), *table_imprint(report), *table_c2(report), *table_c3(report)]
    markdown, latex = serialize_tables(tables, sha)
    with TemporaryDirectory() as directory:
        staged = Path(directory)
        plot_figures(report, staged)
        (staged / "tables.md").write_text(markdown, encoding="utf-8")
        (staged / "tables.tex").write_text(latex, encoding="utf-8")
        (staged / "figure_notes.md").write_text(
            "# Gate C figures\n\n"
            f"Audited report SHA-256 `{sha}`.\n\n"
            "- **Paired key blocks.** Five block differences and the pooled difference, with the pooled conditional 95% CI. "
            "Each block uses its own confirmation key. The interval is for paired prompts conditional on these five keys. "
            "Table 2 gives the underlying points and discordances.\n"
            "- **C2 perturbation curves.** Acceptance before and after PC at four released-target PGD budgets. "
            "Circle/solid and square/dashed lines distinguish pre-PC and post-PC. "
            "The upper row shows full arm cohorts and the lower row shows the common COCO-20 cohort. "
            "Table 3 gives the underlying rates and denominators.\n",
            encoding="utf-8",
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        for file in sorted(staged.iterdir()):
            shutil.copyfile(file, output_dir / file.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        render(args.report, args.out_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Gate C render refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
