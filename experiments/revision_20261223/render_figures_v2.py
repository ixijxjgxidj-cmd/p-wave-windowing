#!/usr/bin/env python3
"""
Render publication-grade Figs. 1–6 into
<ESIN_ROOT>\\outputs\\manuscripts\\esin_revised_final_20261223_v2\\figures\\
fixing:
  - Fig. 3b: complete 2x3 legend covering all 6 plotted marker/color combinations
  - Fig. 5c: generous top margin so '13-station BR LOSO sensitivity' is never clipped
  - Fig. 6a: 'Independent-marginal baseline (ΔS)' replacing 'Permutation baseline (ΔS)'
  - Fig. 6b/6c: unified 'Uncond. 0.5 s success rate (%)' / 'Unconditional 0.5 s success rate'
Read-only on all prior directories.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, r"<ESIN_ROOT>\work\esin_effects_20261221")
import assemble as asm  # noqa: E402

SRC_FIG_DIR = Path(r"<ESIN_ROOT>\outputs\manuscripts\esin_revised_6_1sol_20261222\figures")
OUT_FIG_DIR = Path(r"<ESIN_ROOT>\outputs\manuscripts\esin_revised_final_20261223_v2\figures")
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)


def copy_unchanged():
    for name in ("Fig1.png", "Fig2.png", "Fig4.png"):
        src = SRC_FIG_DIR / name
        dst = OUT_FIG_DIR / name
        assert src.exists(), f"Missing {src}"
        shutil.copy2(src, dst)
        print(f"Copied {dst}")


def build_fig3_v2():
    src_code = Path(r"<ESIN_ROOT>\work\esin_effects_20261221\assemble.py").read_text(encoding="utf-8")
    fn = src_code[src_code.index("def fig3():"):src_code.index("def fig5():")]
    replacements = [
        ("fig = plt.figure(figsize=(12.2, 5.4))", "fig = plt.figure(figsize=(12.2, 5.65))"),
        ("Event-equal MAE on held-out CRLBD (s)", "Event-weighted MAE on held-out CRLBD (s)"),
        ("Expanded rule\\n[0.07, 29.93] s", "Expanded scheme\\n[0.07, 29.93] s"),
        ("Restricted rule\\n[3, 27) s", "Restricted scheme\\n[3, 27) s"),
        ("Matched C (full)", "Paired C (full)"),
        ("Matched C (no time)", "Paired C (no time)"),
        ("add_panel_label(ax, 'b', x=-0.58, y=1.05)", "add_panel_label(ax, 'b', x=-0.58, y=1.18)"),
        (
            "    fig.subplots_adjust(left=0.135, right=0.985, top=0.89, bottom=0.145)",
            "    # 2x3 legend: columns = model/suite (shape), rows = direction (color/fill)\n"
            "    leg_b = [\n"
            "        Line2D([0], [0], marker='D', color='none', markerfacecolor=BLUE_B, markeredgecolor=BLUE_B, markersize=5.4, label='Primary (Δ < 0)'),\n"
            "        Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor=CHARCOAL_A, markeredgewidth=1.4, markersize=5.4, label='Primary (Δ > 0)'),\n"
            "        Line2D([0], [0], marker='^', color='none', markerfacecolor=BLUE_B, markeredgecolor=BLUE_B, markersize=5.4, label='Paired C full (Δ < 0)'),\n"
            "        Line2D([0], [0], marker='^', color='none', markerfacecolor='white', markeredgecolor=CHARCOAL_A, markeredgewidth=1.4, markersize=5.4, label='Paired C full (Δ > 0)'),\n"
            "        Line2D([0], [0], marker='v', color='none', markerfacecolor=BLUE_B, markeredgecolor=BLUE_B, markersize=5.4, label='Paired C no-time (Δ < 0)'),\n"
            "        Line2D([0], [0], marker='v', color='none', markerfacecolor=ACCENT_RED, markeredgecolor=ACCENT_RED, markersize=5.4, label='Paired C no-time (Δ > 0)'),\n"
            "    ]\n"
            "    fig.legend(handles=leg_b, loc='upper center', bbox_to_anchor=(0.725, 0.992), ncol=3,\n"
            "               frameon=True, facecolor='white', edgecolor='#D8DDE3', fontsize=7.1,\n"
            "               columnspacing=0.95, handletextpad=0.35, labelspacing=0.32)\n"
            "    fig.subplots_adjust(left=0.135, right=0.985, top=0.805, bottom=0.140)",
        ),
        ("out = FINAL / 'figures/Fig3.png'", f"out = Path(r'{OUT_FIG_DIR / 'Fig3.png'}')"),
        ("fig.savefig(out, dpi=300)", "fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.12)"),
    ]
    for old, new in replacements:
        assert old in fn, f"Fig3 missing: {old}"
        fn = fn.replace(old, new)
    ns = dict(asm.__dict__)
    ns["Path"] = Path
    exec(compile(fn + "\nfig3()\n", "fig3_v2", "exec"), ns)


def build_fig5_v2():
    source, code, prefix = asm._figure_prefix()
    fn = code[code.index("def build_fig5():"):code.index("# =============================================================================\n# FIG 6:")]
    static_s4b_path = str(asm.resource(4) / "static_weighting_schedules.csv")
    replacements = [
        ("fig = plt.figure(figsize=(12.6, 5.4))", "fig = plt.figure(figsize=(12.6, 5.75))"),
        (
            '            v3 = st_dense["S4_Uniform_Delta_s"]',
            f'            _st_sched = pd.read_csv(r"{static_s4b_path}")\n'
            '            v3 = float(_st_sched[(_st_sched["panel"] == "BR_dense") & (_st_sched["schedule"] == "S4b")].iloc[0]["Delta_MAE_s"])',
        ),
        (
            '            v3 = e9_s[(e9_s["dataset"] == "BR_dense") & (e9_s["model"] == m) & (e9_s["scenario"] == "S4_Uniform_in_time_real_support")].iloc[0]["Delta_MAE_s"]',
            '            v3 = e9_s[(e9_s["dataset"] == "BR_dense") & (e9_s["model"] == m) & (e9_s["scenario"] == "S4b_Uniform_in_time_fine_bins_sensitivity")].iloc[0]["Delta_MAE_s"]',
        ),
        ('ax3.scatter(ittb_l["Delta_MAE_s"], y + 0.12, s=26, marker="x", color=ACCENT_RED, lw=1.4, zorder=6)',
         'ax3.scatter(ittb_l["Delta_MAE_s"], y + 0.12, s=26, marker="x", color=ACCENT_RED, lw=1.4, zorder=6, label="BR.ITTB omitted" if mi == 0 else None)'),
        ('ax3.set_title("13-station BR LOSO robustness", fontsize=9.8, pad=36)',
         'ax3.set_title("13-station BR LOSO sensitivity", fontsize=9.8, pad=45)'),
        ('add_panel_label(ax3, "c", x=-0.30, y=1.10)',
         'add_panel_label(ax3, "c", x=-0.30, y=1.15)'),
        ('fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.14)',
         'fig.subplots_adjust(left=0.065, right=0.985, top=0.745, bottom=0.135)'),
        ('fig.savefig(out, dpi=300)', 'fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)'),
        ('BR dense\\n$W_T = 31.6\\\\%$', 'BR 19-shift\\n$W_T = 31.6\\\\%$'),
        ('Trailing-edge evaluation weight, $p$ (%)', 'Trailing-margin weight, $p$ (%)'),
        ('Trailing-edge transition ($p^*$)', 'Trailing-margin transition ($p^*$)'),
        ('BR dense raw ($W_T = 31.6\\\\%$)', 'BR 19-shift raw ($W_T = 31.6\\\\%$)'),
        ('BR dense $\\\\rightarrow$ uniform-in-time', 'BR 19-shift $\\\\rightarrow$ uniform (19-bin)'),
        ('BR dense-shift reweighting', 'BR shifted-window reweighting'),
        ('BR fixed-grid $\\\\Delta = B - A$ (s)', 'BR fixed grid $\\\\Delta = B - A$ (s)'),
    ]
    for old, new in replacements:
        assert old in fn, f"Fig5 missing: {old}"
        fn = fn.replace(old, new)
    ns = {"FIG_DIR": str(OUT_FIG_DIR), "BASE_OUT": str(asm.BASE), "E9_11": str(asm.EXT)}
    exec(compile(prefix + "\n" + fn + "\nbuild_fig5()\n", str(source), "exec"), ns)


def build_fig6_v2():
    src_code = Path(r"<ESIN_ROOT>\work\esin_effects_20261221\assemble.py").read_text(encoding="utf-8")
    fn = src_code[src_code.index("def fig6():"):src_code.index("if __name__=='__main__':")]
    replacements = [
        ("('BR', 'PhaseNet_restricted', 'BR fixed\\nPhaseNet')", "('BR', 'PhaseNet_restricted', 'BR fixed\\nPhaseNet (static)')"),
        ("Marginal geometry ($\\\\Delta S$)", "Independent-marginal baseline ($\\\\Delta S$)"),
        ("Pairing-gain term ($-\\\\Delta G$)", "Pairing MAE reduction ($-\\\\Delta G$)"),
        ("ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D8DDE3', fontsize=7.5)",
         "ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D8DDE3', fontsize=7.1)"),
        ("'Uncond. ≤ 0.5 s (%)'", "'Uncond. 0.5 s success rate (%)'"),
        ("'Uncond. ≤ 0.5 s success (%)'", "'Uncond. 0.5 s success rate (%)'"),
        ("'Sparse\\ntail'", "'Few\\ndetections'"),
        ("Unconditional 0.5 s yield", "Unconditional 0.5 s success rate"),
        (
            "    axes_c[1].legend(handles=c_handles, loc='lower center', bbox_to_anchor=(0.5, 1.13),\n"
            "                     ncol=4, frameon=True, facecolor='white', edgecolor='#D8DDE3',\n"
            "                     fontsize=8.0, handlelength=2.4, columnspacing=1.5)",
            "    axes_c[1].legend(handles=c_handles, loc='lower center', bbox_to_anchor=(0.5, 1.14),\n"
            "                     ncol=4, frameon=True, facecolor='white', edgecolor='#D8DDE3',\n"
            "                     fontsize=7.9, handlelength=2.3, columnspacing=1.3)",
        ),
        ("out = FINAL / 'figures/Fig6.png'", f"out = Path(r'{OUT_FIG_DIR / 'Fig6.png'}')"),
        ("fig.savefig(out, dpi=300)", "fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.12)"),
    ]
    for old, new in replacements:
        assert old in fn, f"Fig6 missing: {old}"
        fn = fn.replace(old, new)
    ns = dict(asm.__dict__)
    ns["Path"] = Path
    exec(compile(fn + "\nfig6()\n", "fig6_v2", "exec"), ns)


if __name__ == "__main__":
    copy_unchanged()
    build_fig3_v2()
    build_fig5_v2()
    build_fig6_v2()
    print("ALL 6 V2 FIGURES READY.")
