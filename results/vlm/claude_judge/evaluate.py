"""Score the Claude-as-VLM-judge answers against the labels and against M7 / M1 on the same clips.
usage: evaluate.py <vlm_claude dir> <Logs/results> <out dir>"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

D, R, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
key = pd.read_csv(D / 'private/key.csv' if (D / 'private/key.csv').exists() else D / 'key.csv')
ans = []
for f in glob.glob(str(D / 'answers/*.json')):
    cond = Path(f).stem.rsplit('_', 1)[0]
    for a in json.load(open(f)):
        ans.append(dict(clip=a['clip'], condition=cond, success=bool(a['success']), confidence=a.get('confidence')))
ans = pd.DataFrame(ans).drop_duplicates(['clip', 'condition'])
sc = pd.read_csv(R / 'sim/scores.csv').set_index('execution_id')
key['M7'] = key.execution_id.map(sc.S_M7) >= 0.8
key['M1'] = key.execution_id.map(sc.S_M1) >= 0.9
MASKED = {('isaac_lab', 'open_drawer'), ('isaac_sim', 'amr_navigation')}


def rates(y, p):
    tp = (p & y).sum(); tn = (~p & ~y).sum(); P, N = y.sum(), (~y).sum()
    tpr, tnr = tp / P, tn / N
    return dict(n=len(y), accuracy=(tp + tn) / len(y), balanced_accuracy=(tpr + tnr) / 2, TPR=tpr, TNR=tnr)


rows = []
for subset, k in [('all 16 tasks', key), ('without the 2 masked-scene tasks', key[~key.set_index(['platform', 'task']).index.isin(MASKED)])]:
    y = (k.outcome == 'success').to_numpy()
    for cond in ['zero_shot', 'reference']:
        a = k.merge(ans[ans.condition == cond], on='clip')
        rows.append(dict(subset=subset, method=f'Claude Opus 5.5, {cond.replace("_", "-")}', missing=len(k) - len(a),
                         **rates((a.outcome == 'success').to_numpy(), a.success.to_numpy())))
    for m in ['M7', 'M1']:
        rows.append(dict(subset=subset, method=f'Ours {m}', missing=0, **rates(y, k[m].to_numpy())))
summ = pd.DataFrame(rows); summ.to_csv(OUT / 'claude_judge_summary.csv', index=False); print(summ.round(3).to_string())
per = []
for cond in ['zero_shot', 'reference']:
    a = key.merge(ans[ans.condition == cond], on='clip')
    for (p, t), g in a.groupby(['platform', 'task']):
        per.append(dict(condition=cond, platform=p, task=t, **rates((g.outcome == 'success').to_numpy(), g.success.to_numpy())))
for (p, t), g in key.groupby(['platform', 'task']):
    per.append(dict(condition='ours_M7', platform=p, task=t, **rates((g.outcome == 'success').to_numpy(), g.M7.to_numpy())))
    per.append(dict(condition='ours_M1', platform=p, task=t, **rates((g.outcome == 'success').to_numpy(), g.M1.to_numpy())))
per = pd.DataFrame(per); per.to_csv(OUT / 'claude_judge_per_task.csv', index=False)
print(per.pivot_table(index=['platform', 'task'], columns='condition', values='balanced_accuracy').round(2).to_string())

# LaTeX tabular for the paper: the video judge against the proposed metrics on the same executions
def f(v):  # two decimals, round half up (as the other paper tables)
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(round(float(v), 9))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
ins = per[per.task == 'insertion'].groupby('condition').balanced_accuracy.mean()
rows = [('\\emph{Video judge: Claude Opus 5.5, 16 frames per execution}', None, None),
        ('\\quad zero-shot', 'all 16 tasks', 'Claude Opus 5.5, zero-shot'), ('\\quad with the reference video', 'all 16 tasks', 'Claude Opus 5.5, reference'),
        ('\\textbf{Proposed composite similarity (ours), logged signals}', None, None),
        ('\\quad $M_7$ composite (ours)', 'all 16 tasks', 'Ours M7')]
insk = {'Claude Opus 5.5, zero-shot': 'zero_shot', 'Claude Opus 5.5, reference': 'reference', 'Ours M7': 'ours_M7', 'Ours M1': 'ours_M1'}
lines = ['\\begin{tabular}{lcccc}', '\\toprule', '\\textbf{Method} & \\textbf{Bal. acc.} & \\textbf{TPR} & \\textbf{TNR} & \\textbf{Insertion} \\\\']
# best value per column (after rounding, ties included) in bold
cells = {}
for label, subset, method in rows:
    if method is None:
        continue
    r = summ[(summ.subset == subset) & (summ.method == method)].iloc[0]
    i = insk.get(method)
    cells[label] = [f(r.balanced_accuracy), f(r.TPR), f(r.TNR), f(ins[i]) if i in ins else '--']
best = [max(v[k] for v in cells.values() if v[k] != '--') for k in range(4)]
for label, subset, method in rows:
    if method is None:
        lines += ['\\midrule', f'\\multicolumn{{5}}{{l}}{{{label}}} \\\\']; continue
    vals = [f'\\textbf{{{v}}}' if v == best[k] else v for k, v in enumerate(cells[label])]
    lines.append(f'{label} & ' + ' & '.join(vals) + ' \\\\')
lines += ['\\bottomrule', '\\end{tabular}']
open(OUT / 'vlm_table.tex', 'w').write('\n'.join(lines) + '\n')

# paired exact McNemar test, judge vs. M7 on the same executions
from scipy.stats import binomtest
rows = []
for cond in ['zero_shot', 'reference']:
    a = key.merge(ans[ans.condition == cond], on='clip')
    y = a.outcome == 'success'
    judge_ok = a.success == y
    for metric in ('M7', 'M1'):
        ok = a[metric] == y
        b, c = int((ok & ~judge_ok).sum()), int((~ok & judge_ok).sum())
        rows.append(dict(condition=cond, metric=metric, metric_right_judge_wrong=b, judge_right_metric_wrong=c,
                         p_exact_mcnemar=binomtest(b, b + c, 0.5).pvalue))
pd.DataFrame(rows).to_csv(OUT / 'mcnemar.csv', index=False)
print(pd.DataFrame(rows))
