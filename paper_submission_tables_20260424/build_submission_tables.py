from pathlib import Path
import csv

base = Path(__file__).resolve().parent
raw = base / 'raw_csv'
tex = base / 'tex'
md = base / 'markdown'
tex.mkdir(exist_ok=True)
md.mkdir(exist_ok=True)

ROW = r'\\'


def read_csv(name):
    with open(raw / name, 'r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def to_float(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == '' or s == '--':
        return None
    return float(s)


def fmt_num(v, d=3):
    if v is None:
        return '--'
    return f"{v:.{d}f}"


def fmt_pm(m, s, d=3):
    m = to_float(m)
    s = to_float(s)
    if m is None:
        return '--'
    if s is None:
        return fmt_num(m, d)
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def fmt_int(v):
    v = to_float(v)
    if v is None:
        return '--'
    return str(int(round(v)))


def fmt_p(v):
    v = to_float(v)
    if v is None:
        return '--'
    if v < 1e-4:
        return f"{v:.2e}"
    if v < 0.01:
        return f"{v:.4f}"
    return f"{v:.3f}"


def escape_tex(s):
    s = str(s)
    for a, b in {'_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#'}.items():
        s = s.replace(a, b)
    return s


def write_file(path, text):
    path.write_text(text, encoding='utf-8')


def write_tex_table(filename, caption, label, lines, table_env='table', size='small', fit_width=True):
    parts = [
        '% Auto-generated from remote summary CSVs',
        f'\\begin{{{table_env}}}[t]',
        '\\centering',
        f'\\{size}',
        f'\\caption{{{caption}}}',
        f'\\label{{{label}}}',
    ]
    if fit_width:
        parts.append('\\resizebox{\\linewidth}{!}{%')
    parts.extend(lines)
    if fit_width:
        parts.append('}')
    parts.append(f'\\end{{{table_env}}}')
    write_file(tex / filename, '\n'.join(parts) + '\n')


method_map = {
    'few_shot': 'FSVS-Hybrid',
    'fsvs_hybrid_w4': 'FSVS-Hybrid',
    'fsvs_hybrid_w4_strict': 'FSVS-Hybrid',
    'film_only': 'FiLM-only',
    'proto_only': 'Proto-only',
    'zero_shot': 'Zero-shot',
    'knn': 'kNN',
    'proto': 'Proto',
    'rf': 'RF',
}
metric_map = {
    'auroc': 'AUROC',
    'average_precision': 'AP',
    'bedroc80_5': 'BEDROC',
    'ef0_5': 'EF0.5',
    'ef1': 'EF1',
    'nef1': 'NEF1',
    'hit_rate_1pct': 'Hit@1\\%',
}
family_map = {
    'enzyme': 'Enzyme',
    'gpcr': 'GPCR',
    'kinase': 'Kinase',
    'nuclear_receptor': 'Nuclear receptor',
    'transcription_factor': 'Transcription factor',
}


def label_method(x):
    return method_map.get(x, x)


main_rows = read_csv('2026-04-23_analysispack_main_metrics_summary.csv')
paired_rows = read_csv('2026-04-23_analysispack_main_paired.csv')
binding_rows = read_csv('2026-04-23_bindingdb_transfer_main_summary.csv')
dude_rows = read_csv('2026-04-22_dude12_summary.csv')
family_rows = read_csv('2026-04-23_family_breakdown_summary.csv')
eff_rows = read_csv('2026-04-23_efficiency_summary.csv')
kshot_rows = read_csv('2026-04-23_analysispack_kshot_summary.csv')
train_rows = read_csv('2026-04-23_train_scale_summary.csv')
div_rows = read_csv('2026-04-23_top_hit_diversity_summary.csv')
sel_rows = read_csv('2026-04-23_analysispack_selective_prediction_summary.csv')
case_rows = read_csv('2026-04-23_analysispack_case_study_summary.csv')
conf_rows = read_csv('2026-04-23_conformal_uncertainty_summary.csv')

# Table 1
order_methods = ['few_shot', 'zero_shot', 'film_only', 'proto_only']
order_datasets = [('purified_exact', 'Standard (purified exact)'), ('scaffold_heldout', 'Scaffold-heldout')]
lines = [r'\begin{tabular}{llccccc}', r'\toprule', f'Setting & Method & AUROC & AP & BEDROC & EF0.5 & Hit@1\\% {ROW}', r'\midrule']
for i, (ds, ds_label) in enumerate(order_datasets):
    subset = [r for r in main_rows if r['dataset'] == ds and r['method'] in order_methods]
    subset.sort(key=lambda r: order_methods.index(r['method']))
    for j, r in enumerate(subset):
        setting = escape_tex(ds_label) if j == 0 else ''
        lines.append(
            f"{setting} & {label_method(r['method'])} & {fmt_pm(r['auroc_mean'], r['auroc_std'])} & {fmt_pm(r['average_precision_mean'], r['average_precision_std'])} & {fmt_pm(r['bedroc80_5_mean'], r['bedroc80_5_std'])} & {fmt_pm(r['ef0_5_mean'], r['ef0_5_std'], 2)} & {fmt_pm(r['hit_rate_1pct_mean'], r['hit_rate_1pct_std'])} {ROW}"
        )
    if i != len(order_datasets) - 1:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table(
    'table1_main_benchmark.tex',
    'Main benchmark performance on LIT-PCBA under the standard and scaffold-heldout settings. Mean $\\pm$ standard deviation over 45 target-seed runs are reported.',
    'tab:paper_main_benchmark',
    lines,
    table_env='table*',
)

# Table 2
metrics_order = ['auroc', 'average_precision', 'bedroc80_5', 'ef0_5', 'nef1', 'hit_rate_1pct']
subset = [r for r in paired_rows if r['comparison'] == 'scaffold_heldout:few_shot_vs_proto_only']
subset.sort(key=lambda r: metrics_order.index(r['metric']))
lines = [r'\begin{tabular}{lccccc}', r'\toprule', f'Metric & FSVS-Hybrid & Proto-only & $\\Delta$ & W/L/T & $p$-value {ROW}', r'\midrule']
for r in subset:
    digits = 2 if r['metric'] == 'ef0_5' else 3
    lines.append(f"{metric_map[r['metric']]} & {fmt_num(to_float(r['mean_a']), digits)} & {fmt_num(to_float(r['mean_b']), digits)} & {fmt_num(to_float(r['mean_diff']), digits)} & {r['wins']}/{r['losses']}/{r['ties']} & {fmt_p(r['p_value'])} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table(
    'table2_scaffold_significance.tex',
    'Paired significance tests for the scaffold-heldout comparison between FSVS-Hybrid and Proto-only. Wilcoxon signed-rank tests were applied over 45 paired runs.',
    'tab:paper_scaffold_significance',
    lines,
)

# Table 3
bind_order = ['few_shot', 'film_only', 'proto_only', 'zero_shot']
dude_order = ['fsvs_hybrid_w4', 'proto', 'rf', 'knn']
lines = [r'\begin{tabular}{llccccc}', r'\toprule', f'Benchmark & Method & AUROC & AP & Early metric & EF0.5 & Hit@1\\% {ROW}', r'\midrule']
for j, r in enumerate(sorted(binding_rows, key=lambda x: bind_order.index(x['method']))):
    bench = 'BindingDB transfer' if j == 0 else ''
    lines.append(f"{bench} & {label_method(r['method'])} & {fmt_pm(r['auroc_mean'], r['auroc_std'])} & {fmt_pm(r['average_precision_mean'], r['average_precision_std'])} & {fmt_pm(r['bedroc80_5_mean'], r['bedroc80_5_std'])} & {fmt_pm(r['ef0_5_mean'], r['ef0_5_std'], 2)} & {fmt_pm(r['hit_rate_1pct_mean'], r['hit_rate_1pct_std'])} {ROW}")
lines.append(r'\midrule')
for j, r in enumerate(sorted(dude_rows, key=lambda x: dude_order.index(x['method']))):
    bench = 'DUD-E-12' if j == 0 else ''
    lines.append(f"{bench} & {label_method(r['method'])} & {fmt_pm(r['auroc_mean'], r['auroc_std'])} & {fmt_pm(r['average_precision_mean'], r['average_precision_std'])} & {fmt_pm(r['ef1_mean'], r['ef1_std'], 2)} & -- & {fmt_pm(r['hit_rate_1pct_mean'], r['hit_rate_1pct_std'])} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table(
    'table3_external_benchmarks.tex',
    'External benchmark performance. The early-recognition column reports BEDROC for BindingDB transfer and EF1 for DUD-E-12 because the DUD-E-12 summary does not include BEDROC.',
    'tab:paper_external',
    lines,
    table_env='table*',
)

# Table 4
family_order = ['enzyme', 'kinase', 'gpcr', 'nuclear_receptor', 'transcription_factor']
family_targets = {r['target_group']: fmt_int(r['targets']) for r in family_rows if r['method'] == 'fsvs_hybrid_w4_strict'}
lookup = {(r['target_group'], r['method']): r for r in family_rows if r['method'] in ['fsvs_hybrid_w4_strict', 'proto', 'rf']}
lines = [r'\begin{tabular}{lccccccc}', r'\toprule', f'Family & Targets & Hybrid AUROC & Proto AUROC & RF AUROC & Hybrid Hit@1\\% & Proto Hit@1\\% & RF Hit@1\\% {ROW}', r'\midrule']
for fam in family_order:
    if fam not in family_targets:
        continue
    a = lookup.get((fam, 'fsvs_hybrid_w4_strict'))
    b = lookup.get((fam, 'proto'))
    c = lookup.get((fam, 'rf'))
    lines.append(f"{family_map.get(fam, fam)} & {family_targets.get(fam, '--')} & {fmt_num(to_float(a['auroc_mean']) if a else None)} & {fmt_num(to_float(b['auroc_mean']) if b else None)} & {fmt_num(to_float(c['auroc_mean']) if c else None)} & {fmt_num(to_float(a['hit_rate_1pct_mean']) if a else None)} & {fmt_num(to_float(b['hit_rate_1pct_mean']) if b else None)} & {fmt_num(to_float(c['hit_rate_1pct_mean']) if c else None)} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table(
    'table4_family_breakdown.tex',
    'Family-wise breakdown under the scaffold-heldout setting. To keep the main table readable, the manuscript-facing table focuses on AUROC and Hit@1\\%.',
    'tab:paper_family',
    lines,
    table_env='table*',
)

# Table 5
keep_eff = ['fsvs_hybrid_w4', 'proto', 'rf', 'knn']
eff_order = ['fsvs_hybrid_w4', 'proto', 'rf', 'knn']
subset = [r for r in eff_rows if r['method'] in keep_eff]
subset.sort(key=lambda r: eff_order.index(r['method']))
lines = [r'\begin{tabular}{lccccc}', r'\toprule', f'Method & AUROC & Avg. target time (s) & Total runtime (s) & GPU-hour & Query/s {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{label_method(r['method'])} & {fmt_num(to_float(r['auroc_mean']))} & {fmt_num(to_float(r['elapsed_seconds_mean']), 2)} & {fmt_num(to_float(r['elapsed_seconds_total']), 2)} & {fmt_num(to_float(r['gpu_hours_one_gpu_total']), 3)} & {fmt_num(to_float(r['query_samples_per_second_total']), 1)} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table(
    'table5_efficiency.tex',
    'Efficiency comparison on the main protocol. GPU-hour is reported as one-GPU-equivalent time; CPU-style baselines have missing GPU-hour entries because they were profiled without single-GPU usage.',
    'tab:paper_efficiency',
    lines,
)

# Supplement S1
k_order = ['1', '2', '4', '8', '12']
subset = [r for r in kshot_rows if r['method'] in ['few_shot', 'proto_only']]
subset.sort(key=lambda r: (k_order.index(r['support_k']), 0 if r['method'] == 'few_shot' else 1))
lines = [r'\begin{tabular}{llccccc}', r'\toprule', f'$k$ & Method & AUROC & AP & BEDROC & EF0.5 & Hit@1\\% {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{r['support_k']} & {label_method(r['method'])} & {fmt_pm(r['auroc_mean'], r['auroc_std'])} & {fmt_pm(r['average_precision_mean'], r['average_precision_std'])} & {fmt_pm(r['bedroc80_5_mean'], r['bedroc80_5_std'])} & {fmt_pm(r['ef0_5_mean'], r['ef0_5_std'], 2)} & {fmt_pm(r['hit_rate_1pct_mean'], r['hit_rate_1pct_std'])} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table('tableS1_kshot.tex', 'Supplementary Table S1. K-shot analysis under the scaffold-heldout setting.', 'tab:supp_kshot', lines, table_env='table*')

# Supplement S2
subset = sorted(train_rows, key=lambda r: int(float(r['train_scale'])))
lines = [r'\begin{tabular}{lccccc}', r'\toprule', f'Train scale & AUROC & AP & EF1 & Hit@1\\% & Avg. target time (s) {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{fmt_int(r['train_scale'])} & {fmt_pm(r['auroc_mean'], r['auroc_std'])} & {fmt_pm(r['average_precision_mean'], r['average_precision_std'])} & {fmt_pm(r['ef1_mean'], r['ef1_std'], 2)} & {fmt_pm(r['hit_rate_1pct_mean'], r['hit_rate_1pct_std'])} & {fmt_num(to_float(r['elapsed_seconds_mean']), 2)} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table('tableS2_train_scale.tex', 'Supplementary Table S2. Train-scale ablation for FSVS-Hybrid on the main protocol.', 'tab:supp_train_scale', lines)

# Supplement S3
subset = [r for r in conf_rows if r['dataset'] == 'scaffold_heldout' and r['coverage'] in ['0.05', '0.1', '0.2'] and r['method'] in ['few_shot', 'proto_only']]
subset.sort(key=lambda r: (float(r['coverage']), 0 if r['method'] == 'few_shot' else 1))
lines = [r'\begin{tabular}{llccccc}', r'\toprule', f'Coverage & Method & Error rate & Positive rate & Lift & Mean conf. & Mean cred. {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{r['coverage']} & {label_method(r['method'])} & {fmt_num(to_float(r['error_rate_mean']))} & {fmt_num(to_float(r['positive_rate_mean']))} & {fmt_num(to_float(r['lift_vs_base_mean']), 2)} & {fmt_num(to_float(r['mean_confidence_mean']))} & {fmt_num(to_float(r['mean_credibility_mean']))} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table('tableS3_conformal_uncertainty.tex', 'Supplementary Table S3. Conformal-style uncertainty summary under the scaffold-heldout setting.', 'tab:supp_conformal', lines, table_env='table*')

# Supplement S4
subset = [r for r in sel_rows if r['dataset'] == 'scaffold_heldout' and r['coverage'] in ['0.05', '0.1', '0.2'] and r['method'] in ['few_shot', 'proto_only']]
subset.sort(key=lambda r: (float(r['coverage']), 0 if r['method'] == 'few_shot' else 1))
lines = [r'\begin{tabular}{llcccc}', r'\toprule', f'Coverage & Method & Positive rate & Lift vs. base & Active recall & Note {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{r['coverage']} & {label_method(r['method'])} & {fmt_num(to_float(r['positive_rate_mean']))} & {fmt_num(to_float(r['lift_vs_base_mean']), 2)} & {fmt_num(to_float(r['active_recall_mean']))} & higher recall is better {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table('tableS4_selective_prediction.tex', 'Supplementary Table S4. Selective prediction quality under the scaffold-heldout setting using the ranking-based screening summary.', 'tab:supp_selective', lines, table_env='table*')

# Supplement S5
subset = [r for r in div_rows if r['dataset'] == 'scaffold_heldout']
subset.sort(key=lambda r: 0 if r['method'] == 'few_shot' else 1)
lines = [r'\begin{tabular}{lccccc}', r'\toprule', f'Method & Unique scaffolds & Clusters@0.6 & Mean max sim. to support & Max max sim. to support & Top-50 active frac. {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{label_method(r['method'])} & {fmt_pm(r['unique_scaffolds_mean'], r['unique_scaffolds_std'], 2)} & {fmt_pm(r['cluster_count_t0_6_mean'], r['cluster_count_t0_6_std'], 2)} & {fmt_pm(r['top50_mean_max_sim_support_pos_mean'], r['top50_mean_max_sim_support_pos_std'])} & {fmt_pm(r['top50_max_max_sim_support_pos_mean'], r['top50_max_max_sim_support_pos_std'])} & {fmt_pm(r['top50_active_fraction_mean'], r['top50_active_fraction_std'])} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table('tableS5_top_hit_diversity.tex', 'Supplementary Table S5. Top-hit novelty and diversity comparison under the scaffold-heldout setting.', 'tab:supp_diversity', lines, table_env='table*')

# Supplement S6
case_order = [('strong', 'VDR'), ('weak', 'ESR1_ant')]
method_order = ['few_shot', 'proto_only', 'knn']
subset = [r for r in case_rows if (r['case_role'], r['target']) in case_order]
subset.sort(key=lambda r: (case_order.index((r['case_role'], r['target'])), method_order.index(r['method'])))
lines = [r'\begin{tabular}{lllccccc}', r'\toprule', f'Case & Target & Method & AUROC & AP & BEDROC & EF0.5 & Hit@1\\% {ROW}', r'\midrule']
for r in subset:
    lines.append(f"{escape_tex(r['case_role'].capitalize())} & {escape_tex(r['target'])} & {label_method(r['method'])} & {fmt_num(to_float(r['auroc']))} & {fmt_num(to_float(r['average_precision']))} & {fmt_num(to_float(r['bedroc80_5']))} & {fmt_num(to_float(r['ef0_5']), 2)} & {fmt_num(to_float(r['hit_rate_1pct']))} {ROW}")
lines += [r'\bottomrule', r'\end{tabular}']
write_tex_table('tableS6_case_studies.tex', 'Supplementary Table S6. Representative strong and weak case studies used in the manuscript narrative.', 'tab:supp_case', lines, table_env='table*')

manifest = [
    ('table1_main_benchmark.tex', 'Main Table 1', '2026-04-23_analysispack_main_metrics_summary.csv'),
    ('table2_scaffold_significance.tex', 'Main Table 2', '2026-04-23_analysispack_main_paired.csv'),
    ('table3_external_benchmarks.tex', 'Main Table 3', '2026-04-23_bindingdb_transfer_main_summary.csv + 2026-04-22_dude12_summary.csv'),
    ('table4_family_breakdown.tex', 'Main Table 4', '2026-04-23_family_breakdown_summary.csv'),
    ('table5_efficiency.tex', 'Main Table 5', '2026-04-23_efficiency_summary.csv'),
    ('tableS1_kshot.tex', 'Supplementary Table S1', '2026-04-23_analysispack_kshot_summary.csv'),
    ('tableS2_train_scale.tex', 'Supplementary Table S2', '2026-04-23_train_scale_summary.csv'),
    ('tableS3_conformal_uncertainty.tex', 'Supplementary Table S3', '2026-04-23_conformal_uncertainty_summary.csv'),
    ('tableS4_selective_prediction.tex', 'Supplementary Table S4', '2026-04-23_analysispack_selective_prediction_summary.csv'),
    ('tableS5_top_hit_diversity.tex', 'Supplementary Table S5', '2026-04-23_top_hit_diversity_summary.csv'),
    ('tableS6_case_studies.tex', 'Supplementary Table S6', '2026-04-23_analysispack_case_study_summary.csv'),
]
md_lines = [
    '# Submission Table Package',
    '',
    'This folder contains publication-ready table files generated from remote experiment summaries.',
    '',
    '## Table manifest',
    '',
    '| File | Role | Source CSV |',
    '|---|---|---|',
]
for f, role, src in manifest:
    md_lines.append(f'| `{f}` | {role} | `{src}` |')
md_lines += [
    '',
    '## Notes',
    '',
    '- Main manuscript tables were designed to match the KBS paper skeleton in `main_working_draft.tex`.',
    '- Raw CSV mirrors are stored under `raw_csv/` for auditability.',
    '- The package includes both a conformal-style uncertainty table and a ranking-based selective prediction table, because both are useful during manuscript assembly and reviewer response.',
]
write_file(md / 'README.md', '\n'.join(md_lines) + '\n')

hints = [
    '% Replace placeholder table blocks with:',
    '% Section 5: \\input{submission_tables_20260424/tex/table1_main_benchmark}',
    '% Section 5: \\input{submission_tables_20260424/tex/table2_scaffold_significance}',
    '% Section 5: \\input{submission_tables_20260424/tex/table3_external_benchmarks}',
    '% Section 6: \\input{submission_tables_20260424/tex/table4_family_breakdown}',
    '% Section 6: \\input{submission_tables_20260424/tex/table5_efficiency}',
]
write_file(md / 'manuscript_input_hints.txt', '\n'.join(hints) + '\n')

print('TABLE_PACKAGE_BUILT')

