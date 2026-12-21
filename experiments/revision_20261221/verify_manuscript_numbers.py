#!/usr/bin/env python3
"""
Programmatic numerical ground-truth extractor and V4.0 manuscript quality auditor.
Reads ONLY verified experiment CSVs and the isolated V4.0 draft/DOCX files.
"""
import json
import os
import re
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

BASE_OUT = r"<ESIN_ROOT>\outputs\manuscripts\esin_v4_integrated_20261220"
V2 = r"<ESIN_ROOT>\outputs\esin_v2_20261220"
E9_11 = r"<ESIN_ROOT>\outputs\esin_e9_e11_20261220"


def build_ground_truth():
    gt = {}

    # E1: Marginal geometry vs pairing gain (Delta_M = Delta_S - Delta_G)
    e1 = pd.read_csv(os.path.join(V2, "E1", "E1_AB_decomposition.csv"))
    e1_m = e1[e1["seed"] == "mean3"]
    gt["E1_decomposition"] = {}
    for _, r in e1_m.iterrows():
        key = f"{r['panel']}__{r['model']}"
        gt["E1_decomposition"][key] = {
            "Delta_M": round(float(r["Delta_B_minus_A_s"]), 4),
            "Delta_S": round(float(r["geometric_gap_s"]), 4),
            "Delta_G": round(float(r["gain_gap_s"]), 4),
            "ratio_pct": round(float(r["geometric_to_actual_ratio"]) * 100.0, 2),
            "identity_residual": abs(float(r["Delta_B_minus_A_s"]) - (float(r["geometric_gap_s"]) - float(r["gain_gap_s"]))),
        }

    # E1: Oracle constant & fixed 15s center
    e1_o = pd.read_csv(os.path.join(V2, "E1", "E1_oracle_constant_reference.csv"))
    gt["E1_oracle"] = e1_o.to_dict(orient="records")

    # E3: Multi-threshold BR 4-way trade-off
    e3_br = pd.read_csv(os.path.join(V2, "E3", "E3_BR_tradeoff_analysis.csv"))
    gt["E3_BR_tradeoff_taus_all_4_hold"] = e3_br[e3_br.get("all_four_hold", False) == True]["tau"].tolist() if "all_four_hold" in e3_br.columns else []
    e3_s = pd.read_csv(os.path.join(V2, "E3", "E3_multithreshold_summary.csv"))
    gt["E3_key_rows"] = {}
    for pan in ["BR", "CEED", "PNSN", "CRLBD_A", "CRLBD_B"]:
        for tau in [0.05, 0.30, 0.50, 0.70, 0.80, 0.90]:
            sub = e3_s[(e3_s["panel"] == pan) & (e3_s["scope"] == "all") & (np.isclose(e3_s["tau"], tau))]
            if len(sub):
                r = sub.iloc[0]
                gt["E3_key_rows"][f"{pan}_tau{tau:.2f}"] = {
                    "A_det_pct": round(float(r["A_detection_rate"]) * 100, 2),
                    "B_det_pct": round(float(r["B_detection_rate"]) * 100, 2),
                    "d_det_pp": round(float(r["delta_detection_rate"]) * 100, 2),
                    "A_succ500_pct": round(float(r["A_success_500ms"]) * 100, 2),
                    "B_succ500_pct": round(float(r["B_success_500ms"]) * 100, 2),
                    "d_succ500_pp": round(float(r["delta_success_500ms"]) * 100, 2),
                    "A_cond_hit_pct": None if pd.isna(r["A_conditional_hit_500ms"]) else round(float(r["A_conditional_hit_500ms"]) * 100, 2),
                    "B_cond_hit_pct": None if pd.isna(r["B_conditional_hit_500ms"]) else round(float(r["B_conditional_hit_500ms"]) * 100, 2),
                    "A_cond_MAE_s": None if pd.isna(r["A_conditional_MAE_s"]) else round(float(r["A_conditional_MAE_s"]), 3),
                    "B_cond_MAE_s": None if pd.isna(r["B_conditional_MAE_s"]) else round(float(r["B_conditional_MAE_s"]), 3),
                }

    # E5/E4: Static vs Dynamic PhaseNet & expanded-B checkpoint reselection
    e5 = pd.read_csv(os.path.join(V2, "E5", "E5_static_dynamic_interactions.csv"))
    gt["E5_E4"] = {}
    for _, r in e5[(e5["region"] == "all") & (e5["decoder"] == "restricted") & (e5["metric"] == "MAE_s")].iterrows():
        k = f"{r['panel']}__{r['selection']}"
        gt["E5_E4"][k] = {
            "Static_A": None if pd.isna(r["Static_A"]) else round(float(r["Static_A"]), 4),
            "Static_B": None if pd.isna(r["Static_B"]) else round(float(r["Static_B"]), 4),
            "Delta_static": None if pd.isna(r["Delta_static"]) else round(float(r["Delta_static"]), 4),
            "Dynamic_A": None if pd.isna(r["Dynamic_A"]) else round(float(r["Dynamic_A"]), 4),
            "Dynamic_B": None if pd.isna(r["Dynamic_B"]) else round(float(r["Dynamic_B"]), 4),
            "Delta_dynamic": None if pd.isna(r["Delta_dynamic"]) else round(float(r["Delta_dynamic"]), 4),
            "I_static": None if pd.isna(r["I_static"]) else round(float(r["I_static"]), 4),
            "I_dynamic": None if pd.isna(r["I_dynamic"]) else round(float(r["I_dynamic"]), 4),
            "J": None if pd.isna(r["J"]) else round(float(r["J"]), 4),
        }

    # E7: PhaseNet external
    e7 = pd.read_csv(os.path.join(V2, "E7", "E7_phasenet_external_summary.csv"))
    gt["E7_external"] = {}
    for _, r in e7[(e7["scope"] == "all") & (e7["decoder"].isin(["restricted", "full"]))].iterrows():
        gt["E7_external"][f"{r['panel']}__{r['decoder']}"] = {
            "A_MAE": round(float(r["A_MAE_s"]), 4),
            "B_MAE": round(float(r["B_MAE_s"]), 4),
            "Delta": round(float(r["delta_MAE_s"]), 4),
            "K_L": round(float(r["delta_K_leading_s"]), 4),
            "K_I": round(float(r["delta_K_interior_s"]), 4),
            "K_T": round(float(r["delta_K_trailing_s"]), 4),
        }

    # E8: Same-platform T4 explicit-time ablation
    e8 = pd.read_csv(os.path.join(V2, "E8", "E8_same_platform_ablation.csv"))
    gt["E8_same_T4"] = {}
    for _, r in e8[e8["scope"] == "all"].iterrows():
        gt["E8_same_T4"][r["panel"]] = {
            "delta_full_T4": round(float(r["delta_full_T4_s"]), 4),
            "delta_no_time_T4": round(float(r["delta_no_time_T4_s"]), 4),
            "H_s": round(float(r["H_s"]), 4),
            "I_full_T4": None if pd.isna(r["I_full_T4_s"]) else round(float(r["I_full_T4_s"]), 4),
            "I_no_time_T4": None if pd.isna(r["I_no_time_T4_s"]) else round(float(r["I_no_time_T4_s"]), 4),
        }

    # E9: Transition boundaries & S1/S4 reweighting
    e9_b = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_ranking_transition_boundaries.csv"))
    gt["E9_boundaries"] = {}
    for _, r in e9_b[e9_b["scope"] == "pooled_3seed"].iterrows():
        gt["E9_boundaries"][f"{r['dataset']}__{r['model']}"] = {
            "W_T_pct": round(float(r["W_T"]) * 100.0, 2),
            "p_star_pct": None if pd.isna(r["p_star"]) else round(float(r["p_star"]) * 100.0, 2),
            "p_star_ci_low_pct": None if pd.isna(r["p_star_boot_ci_low"]) else round(float(r["p_star_boot_ci_low"]) * 100.0, 2),
            "p_star_ci_high_pct": None if pd.isna(r["p_star_boot_ci_high"]) else round(float(r["p_star_boot_ci_high"]) * 100.0, 2),
        }

    e9_s = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_predefined_weighting_scenarios.csv"))
    gt["E9_scenarios"] = {}
    for _, r in e9_s[(e9_s["tier"] == "priority") & (e9_s["scenario"].isin(["S1_Original_protocol", "S3_Equal_segment", "S4_Uniform_in_time_real_support", "S4b_Uniform_in_time_fine_bins_sensitivity"]))].iterrows():
        gt["E9_scenarios"][f"{r['dataset']}__{r['model']}__{r['scenario']}"] = round(float(r["Delta_MAE_s"]), 4)

    # E10: Matched interior/edge & additive edge shares
    e10_sub = pd.read_csv(os.path.join(E9_11, "10_matched_interior_evaluation", "E10_all_subsets_summary.csv"))
    gt["E10_subsets"] = {}
    for _, r in e10_sub.iterrows():
        gt["E10_subsets"][f"{r['model']}__{r['layer_subset']}"] = {
            "records": int(r["records"]),
            "Delta_R": round(float(r["Delta_R_s"]), 4),
            "Delta_E": round(float(r["Delta_E_s"]), 4),
            "I_rule": round(float(r["I_rule_s"]), 4),
            "sign_reversed": bool(r["sign_reversed"]),
        }
    e10_dec = pd.read_csv(os.path.join(E9_11, "10_matched_interior_evaluation", "E10_full_record_additive_decomposition.csv"))
    gt["E10_edge_shares"] = {}
    for _, r in e10_dec[e10_dec["seed"] == "pooled"].iterrows():
        gt["E10_edge_shares"][r["model"]] = {
            "I_all": round(float(r["I_all_s"]), 4),
            "H_L": round(float(r["H_L_s"]), 4),
            "H_I": round(float(r["H_I_s"]), 4),
            "H_T": round(float(r["H_T_s"]), 4),
            "share_edge_pct": round(float(r["share_edge"]) * 100.0, 2),
        }

    # E11: LOSO summary & BR.ITTB
    e11_l = pd.read_csv(os.path.join(E9_11, "11_station_robustness", "E11_loso_fixed_grid.csv"))
    gt["E11_LOSO_BR_fixed"] = {}
    for m in e11_l["model"].unique():
        sub = e11_l[(e11_l["model"] == m) & (e11_l["subset_type"] == "loso") & (e11_l["weighting_mode"] == "recomputed")]
        full = e11_l[(e11_l["model"] == m) & (e11_l["subset_type"] == "full")].iloc[0]
        ittb = sub[sub["excluded_station"] == "BR.ITTB"].iloc[0]
        gt["E11_LOSO_BR_fixed"][m] = {
            "full_Delta": round(float(full["Delta_MAE_s"]), 4),
            "loso_min": round(float(sub["Delta_MAE_s"].min()), 4),
            "loso_max": round(float(sub["Delta_MAE_s"].max()), 4),
            "reversals": int(sub["sign_reversed"].sum()),
            "omit_ITTB_Delta": round(float(ittb["Delta_MAE_s"]), 4),
            "omit_ITTB_shift_ms": round((float(ittb["Delta_MAE_s"]) - float(full["Delta_MAE_s"])) * 1000.0, 2),
            "omit_ITTB_p_star_shift": round(float(ittb["p_star"]) - float(full["p_star"]), 4) if pd.notna(full["p_star"]) else None,
        }

    out_path = os.path.join(BASE_OUT, "deliverables", "NUMERICAL_GROUND_TRUTH.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(gt)} ground-truth groups).")
    return gt


BANNED_INTERNAL_RE = re.compile(
    r"\b(?:E(?:[1-9]|1[01])|EXP-\d+|Round\s*5|Slurm|Colab\s+Paid|FUSE|SHA-?256|\.parquet|1e-1[0-9]|10\^\{?-1[0-9]\}?)\b",
    re.IGNORECASE,
)
BANNED_AI_TELLS = [
    "it is worth noting",
    "notably,",
    "crucially,",
    "importantly,",
    "taken together,",
    "collectively,",
    "furthermore,",
    "moreover,",
    "in summary,",
    "compelling evidence",
    "holistic",
    "definitively proves",
    "underscore",
    "delve",
    "leverage",
    "robust framework",
    "seamless",
]


def audit_markdown(md_path):
    text = open(md_path, encoding="utf-8").read()
    lines = text.splitlines()

    # Extract prose lines (exclude tables, headings, equations, references, captions)
    prose_paras = []
    in_refs = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("## References") or s.startswith("# References"):
            in_refs = True
        if in_refs or not s:
            continue
        if s.startswith("#") or s.startswith("|") or s.startswith("$$") or s.startswith("**Fig.") or s.startswith("**Table ") or s.startswith("*Note") or s.startswith("Note.") or s.startswith("- "):
            continue
        prose_paras.append(s)

    # Split prose into sentences cleanly
    sents = []
    for p in prose_paras:
        # Protect abbreviations like Fig., Eq., al., vs., e.g., i.e., No., s., Dr., etc. and decimals
        p_clean = re.sub(r"\b(Fig|Figs|Eq|Eqs|al|vs|No|Dr|St|Sec|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.", r"\1<DOT>", p)
        p_clean = re.sub(r"\b(e\.g|i\.e)\.", lambda m: m.group(0).replace(".", "<DOT>"), p_clean)
        p_clean = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", p_clean)
        p_clean = re.sub(r"\b(BR|CL|UW|CI|NC|BK|IU)\.", r"\1<DOT>", p_clean)
        for seg in re.split(r"(?<=[.!?])\s+", p_clean):
            seg = seg.replace("<DOT>", ".").strip()
            wc = len(re.findall(r"\S+", seg))
            if wc >= 3:
                sents.append((wc, seg))

    wcs = [w for w, _ in sents]
    over30 = [(w, s) for w, s in sents if w > 30]
    over35 = [(w, s) for w, s in sents if w > 35]

    # Check banned internal IDs & AI tells across ENTIRE document (except References)
    body_before_refs = text.split("## References")[0]
    internal_hits = BANNED_INTERNAL_RE.findall(body_before_refs)
    ai_hits = []
    lower_body = body_before_refs.lower()
    for phrase in BANNED_AI_TELLS:
        cnt = lower_body.count(phrase)
        if cnt:
            ai_hits.append((phrase, cnt))

    # Extract Abstract and Conclusions word counts
    abs_m = re.search(r"##\s*Abstract\s*\n+(.*?)(?=\n##|\n\*\*Keywords)", text, re.S)
    abs_wc = len(re.findall(r"\S+", abs_m.group(1))) if abs_m else -1

    conc_m = re.search(r"##\s*6\.?\s*Conclusions\s*\n+(.*?)(?=\n##\s*Supplementary)", text, re.S)
    if conc_m:
        conc_paras = [p.strip() for p in conc_m.group(1).strip().split("\n\n") if p.strip()]
        conc_wc = len(re.findall(r"\S+", conc_m.group(1)))
    else:
        conc_paras, conc_wc = [], -1

    # Body words (Sections 1-6 incl. captions & notes, matching baseline definition)
    sec1_m = re.search(r"(##\s*1\.?\s*Introduction.*?)##\s*Supplementary Information", text, re.S)
    body_wc = len(re.findall(r"\S+", sec1_m.group(1))) if sec1_m else -1

    # Check 7 placeholders
    placeholders = re.findall(r"\[Author to [^\]]+\]", text)

    report = {
        "abstract_words": abs_wc,
        "body_sections_1_to_6_words": body_wc,
        "conclusions_paragraphs": len(conc_paras),
        "conclusions_words": conc_wc,
        "total_prose_sentences": len(sents),
        "mean_sentence_words": round(float(np.mean(wcs)), 1) if wcs else 0,
        "median_sentence_words": round(float(np.median(wcs)), 1) if wcs else 0,
        "max_sentence_words": max(wcs) if wcs else 0,
        "sentences_gt_30": len(over30),
        "sentences_gt_35": len(over35),
        "longest_sentences": sorted(over30, reverse=True)[:10],
        "banned_internal_hits": internal_hits,
        "banned_ai_tells": ai_hits,
        "author_placeholders_count": len(placeholders),
        "author_placeholders": placeholders,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    build_ground_truth()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        audit_markdown(sys.argv[1])
