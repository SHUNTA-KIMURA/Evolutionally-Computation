"""Paired HC/SA results and figures. Baseline data remain in their original directory."""
import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from . import visualization as viz
from .logging_utils import atomic_json

VARIANTS=('darwinian','hc_baldwinian','sa_baldwinian','hc_lamarckian','sa_lamarckian')
LABELS={'darwinian':'Darwinian','hc_baldwinian':'Baldwinian / HC','sa_baldwinian':'Baldwinian / SA',
        'hc_lamarckian':'Lamarckian / HC','sa_lamarckian':'Lamarckian / SA'}
COLORS={'darwinian':'#666666','hc_baldwinian':'#eea53b','sa_baldwinian':'#b96809',
        'hc_lamarckian':'#6abc9b','sa_lamarckian':'#16734f'}


def bar_panels(group,mode,ids,figroot):
    for field,ylabel,name in [('energy','Final best energy','final_energy'),('time','Wall-clock time (s)','runtime')]:
        fig,axes=viz.panels(ids)
        for ax,bid in zip(axes,ids):
            for j,v in enumerate(VARIANTS):
                rs=group[(mode,bid,v)]
                vals=np.array([r['best']['energy'] if field=='energy' else r['elapsed_seconds'] for r in rs])
                ax.bar(j,vals.mean(),yerr=vals.std(ddof=1),color=COLORS[v],capsize=2,alpha=.85)
                ax.scatter(np.full(len(vals),j)+np.linspace(-.1,.1,len(vals)),vals,s=9,c='black',alpha=.4)
            ax.set_xticks(range(5),['D','B / HC','B / SA','L / HC','L / SA'],rotation=15)
            ax.set(title=bid,ylabel=ylabel);ax.grid(axis='y',alpha=.15)
        fig.suptitle(f'{mode.capitalize()} budget | mean ± sample SD; dots = seeds | D: Darwinian, B: Baldwinian, L: Lamarckian')
        viz.save(fig,figroot,f'{mode}_{name}')


def paired_plot(rows,mode,ids,figroot):
    fig,axes=viz.panels(ids)
    for ax,bid in zip(axes,ids):
        for i,algo in enumerate(('baldwinian','lamarckian')):
            values=np.array([r['delta_energy_sa_minus_hc'] for r in rows if r['mode']==mode and r['benchmark']==bid and r['algorithm']==algo])
            ax.bar(i,values.mean(),yerr=values.std(ddof=1),capsize=3,color=COLORS['sa_'+algo])
            ax.scatter(np.full(len(values),i)+np.linspace(-.1,.1,len(values)),values,s=16,c='black',alpha=.5)
        ax.axhline(0,color='0.4',lw=1);ax.set_xticks((0,1),('Baldwinian','Lamarckian'))
        ax.set(title=bid,ylabel='Paired final energy: SA minus HC');ax.grid(axis='y',alpha=.15)
    fig.suptitle(f'{mode.capitalize()} budget | negative favors SA; mean ± sample SD; paired by sequence and seed')
    viz.save(fig,figroot,f'{mode}_paired_energy_difference')


def export_focus(group,rows,bid,root,modes):
    root.mkdir(parents=True,exist_ok=True)
    original=viz.save
    def save_focus(fig,folder,name):
        fig.set_size_inches(6.8,4.4)
        if name.endswith(('final_energy','runtime')):
            fig.axes[0].set_xticks(range(5),['Darwinian','Baldwinian\nHC','Baldwinian\nSA','Lamarckian\nHC','Lamarckian\nSA'],rotation=0)
        title=fig._suptitle.get_text().split('|')[0].strip()
        fig.suptitle(f'{title} | mean ± sample SD across five seeds',fontsize=10)
        original(fig,folder,name)
    try:
        viz.save=save_focus
        for mode in modes:
            viz.convergence(group,mode,[bid],root)
            bar_panels(group,mode,[bid],root)
            paired_plot(rows,mode,[bid],root)
    finally: viz.save=original


def sa_structures(sa,ids,root):
    from .hp_model import contacts,energy
    for bid in ids:
        fig=plt.figure(figsize=(10,5),layout='constrained')
        for i,algo in enumerate(('baldwinian','lamarckian')):
            r=min((r for r in sa if r['benchmark']['id']==bid and r['algorithm']==algo),key=lambda r:r['best']['energy'])
            points=r['best']['points'];seq=r['benchmark']['expanded'];assert energy(seq,points)==r['best']['energy']
            p=np.array(points);mask=np.array([s=='H' for s in seq]);ax=fig.add_subplot(1,2,i+1,projection='3d')
            ax.plot(*p.T,c='0.45',lw=1,label='Backbone')
            ax.scatter(*p[mask].T,c='#d65348',s=42,label='H')
            ax.scatter(*p[~mask].T,c='#5798c6',s=23,label='P')
            for j,k in contacts(seq,points):ax.plot(*p[[j,k]].T,c='#713b8a',ls='--',lw=1)
            ax.plot([],[],[],c='#713b8a',ls='--',label='Nonconsecutive H-H')
            ax.set(title=f'{viz.NAMES.get(algo,algo.capitalize())} / SA | E = {r["best"]["energy"]}\n{r["config"]["budget_mode"]}, seed {r["seed"]}',xlabel='x',ylabel='y',zlabel='z')
            span=max(np.ptp(p,axis=0).max(),1)+1;center=(p.min(0)+p.max(0))/2
            ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2);ax.set_zlim(center[2]-span/2,center[2]+span/2)
            ax.set_box_aspect((1,1,1));ax.view_init(elev=24,azim=35)
            if i==0:ax.legend(fontsize=7,loc='upper left')
        fig.suptitle(f'{bid} | best observed SA structures across budgets and seeds')
        viz.save(fig,root,f'structure_{bid}_sa')


def sum_terminations(runs):
    totals=defaultdict(int)
    for r in runs:
        for key,value in r['local_terminations'].items(): totals[key]+=value
    return totals


def report(rows,summary,sa,config,baseline,output,figroot):
    lines=['# Simulated Annealing拡張の実験結果','',
        f'ベースライン390試行の完了後、SA拡張{len(sa)}/260試行を実行。HCの実測値は `{baseline}` から読み、変更していない。','',
        '## 条件と実装','',
        '本比較前に長さ8・48の2配列、2 seeds、2予算方式、2手法のSAパイロット16試行を `results/sa_pilot/` に保存した。本比較では温度設定を変えず、ベースラインと同じGA予算へ拡大した。','',
        'Baldwinian・Lamarckianの局所探索だけをSAへ置き換えた。Darwinianは学習を行わないためベースラインを参照線として再利用し、同一実験を重複実行しない。'
        '配列、seed、初期集団、GA操作、集団30、40世代、局所探索64評価、全体12,000評価はHC比較と同じ。両方の予算方式で13配列×5 seeds×2手法、合計260試行。','',
        '```json',json.dumps(config,indent=2,ensure_ascii=False),'```','',
        'SAはHCと同じpivot・head end・corner flip近傍を使用。各候補評価kで `T(k)=1.5*(0.05/1.5)^(k/63)` とし、個体ごとに温度をリセットする。'
        '改善・同点は常に、悪化は `exp(-(E_new-E_current)/T)` の確率で受理する。冷却の進行は無効な提案数ではなく実際のエネルギー評価回数による。'
        '途中状態は悪化してよいが、評価・Baldwinianの表現型・Lamarckianの継承には探索中の最良構造を返す。したがって保存したLearning Gainは非負である。',
        '無効・無変更候補は評価しない。最大 `max(1000,200*64)` 提案の安全上限を設け、到達時は `proposal_budget` として評価上限終了と区別する。'
        'SAは近傍局所最適への収束を終了条件とせず、局所/全体評価予算または提案上限で止まる。stepsはSAでは受理した移動数で、HCの改善回数と同義ではない。',
        '温度は実験前に固定した1設定のみ。最適な温度やSA一般の性能を示す実験ではない。HCのランダム順first-improvementとSAのランダム提案では、訪問する候補の順も異なる。','',
        '## 同じ配列・seedでの差','',
        'ΔE=SA最終最良E−HC最終最良E。負はSAの改善。SDは5 seedの標本標準偏差。Win/Tie/LossはSAから見た個別seedの比較。',
        '| Budget | Sequence | Algorithm | HC mean E | SA mean E | Mean ΔE ± SD | W/T/L | HC time (s) | SA time (s) |',
        '|---|---|---|---:|---:|---:|---|---:|---:|']
    for s in summary:
        lines.append(f'| {s["mode"]} | {s["benchmark"]} | {s["algorithm"]} | {s["mean_hc_energy"]:.2f} | {s["mean_sa_energy"]:.2f} | {s["mean_delta"]:.2f} ± {s["sd_delta"]:.2f} | {s["wins"]}/{s["ties"]}/{s["losses"]} | {s["mean_hc_seconds"]:.3f} | {s["mean_sa_seconds"]:.3f} |')
    lines+=['','## 実測からの観察','']
    for mode in config['budget_modes']:
        for algo in config['algorithms']:
            rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark'].startswith('hp48')]
            deltas=np.array([r['delta_energy_sa_minus_hc'] for r in rr]);wins=int((deltas<0).sum());ties=int((deltas==0).sum());losses=int((deltas>0).sum())
            lines.append(f'- {mode} / {algo}：48-merの50組で平均ΔE={deltas.mean():.2f}、SAの勝/同/負={wins}/{ties}/{losses}。HC目標到達{sum(r["hc_success"] for r in rr)}/50、SA目標到達{sum(r["sa_success"] for r in rr)}/50。')
    final_searches=[p['local_search'] for r in sa for p in r['final_population']]
    up=sum(p['accepted_uphill'] for p in final_searches); neutral=sum(p['accepted_neutral'] for p in final_searches)
    lines+=['',f'最終集団で評価済みの{len(final_searches)}個体の学習ログには、悪化移動の受理が{up}回、同点移動の受理が{neutral}回記録された。この数は最終集団だけの集計で、全世代の合計ではない。','',
        '## 図とデータ','',
        '- `*_best_vs_generation/evaluations/seconds`：Darwinian、Baldwinian/HC・SA、Lamarckian/HC・SAの累積最良E。平均±SDを示し、各群で最短の試行終了時点まで描く。',
        '- `*_final_energy`・`*_runtime`：各手法の平均±SDとseedごとの値。',
        '- `*_paired_energy_difference`：同じ配列・seedでのSA−HC。0より下がSAの改善。',
        '- `*_learning`・`*_gain`・`*_diversity`：学習前後、gain、多様性の推移。部分集団を完全世代と混ぜない。',
        '- `report_hp48_02/`：1配列に絞った比較図。6.8×4.4インチで、レポートに貼りやすいPNG/PDFを追加出力する。',
        '- `structure_*_sa`：SAによる各手法の最良観測構造。典型例ではなく全seed・両予算での最良例。',
        f'- 生データと交叉ログ：`{output}`、対比較：`{output}/paired_runs.csv`、集計：`{output}/paired_summary.csv`。',
        '- 未到達試行の到達世代・時刻・評価回数はnull。目標値を達成したことにしていない。','',
        '## 局所探索の終了理由','',
        '```json',json.dumps(dict(sum_terminations(sa)),indent=2),'```','',
        'SAにlocal_optimumの終了を割り当てず、予算終了を明示している。','',
        '## 限界','',
        '5 seed、局所探索64評価、単一の温度設定での観測であり、有意差や一般的優劣を主張しない。'
        '固定世代ではHC/SAの評価数が異なる場合があり、固定評価数でも無効候補生成・受理判定・ログ保存の時間は等しくならない。'
        '同じPCで逐次実行したが、HC/SAは別の時間帯で測定したため、他アプリの負荷や温度の影響は残る。'
        '最短の試行終了点までの曲線なので、壁時計時間が長い側の末尾を比較のため延長補間していない。'
        '提案分布と有限冷却の最適化ヒューリスティックであり、平衡分布の標本化や大域最適への収束は主張しない。'
        'このSA実験には拡張B〜Gを含めない。追加承認されたMomentumは別章で扱う。','',
        '## 再現','',
        '```sh','caffeinate -is /bin/sh scripts/run_sa.sh','```','',
        'SAの実装と戦略アダプターのハッシュも試行のfingerprintに含め、既存のHCコードを変更せずに探索関数を差し替える。'
        '中断時は世代チェックポイントと乱数状態から再開する。','',
        '## 出典','',
        'Kirkpatrick, Gelatt & Vecchi (1983), Optimization by Simulated Annealing, Science 220(4598):671–680. '
        'https://www.science.org/doi/10.1126/science.220.4598.671 。書誌・概要を確認し、Metropolis受理と指数冷却を本問題用に実装した。元論文のコードや温度設定の再現ではない。']
    validation=Path(output)/'validation.json'
    if validation.exists():
        v=json.loads(validation.read_text()); i=lines.index('## 出典')
        lines[i:i]=['## 保存結果の検証','',f'全{v["runs_validated"]}試行の最良構造・最終集団・評価数を検査し、{v["events_scanned"]}件の生成ログを走査した。各世代の先頭イベント{v["events_geometry_energy_checked"]}件について親子の構造・エネルギーを独立計算で照合し、passed。詳細は `results/sa/validation.json`。','']
    text='\n'.join(lines)+'\n';Path('RESULTS_SA.md').write_text(text)
    baseline_report=Path('RESULTS.md');body=baseline_report.read_text().split('\n<!-- SA_EXTENSION -->')[0]
    baseline_report.write_text(body+'\n<!-- SA_EXTENSION -->\n\n'+text.replace('# Simulated Annealing拡張の実験結果','## Simulated Annealing拡張の実験結果',1))


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',default='results/baseline');p.add_argument('--sa',default='results/sa');p.add_argument('--figures',default='figures/sa_comparison')
    a=p.parse_args();base=Path(a.baseline);root=Path(a.sa);figroot=Path(a.figures);figroot.mkdir(parents=True,exist_ok=True)
    hc=[json.loads(p.read_text()) for p in sorted(base.glob('*/result.json'))]
    sa=[json.loads(p.read_text()) for p in sorted(root.glob('*/result.json'))]
    config=json.loads((root/'manifest.json').read_text())['config'];expected=len(config['benchmarks'])*len(config['seeds'])*len(config['algorithms'])*len(config['budget_modes'])
    assert len(sa)==expected, 'Complete SA trials before paired aggregation'
    lookup={(r['config']['budget_mode'],r['benchmark']['id'],r['algorithm'],r['seed']):r for r in hc}
    rows=[];groups=defaultdict(list)
    for r in sa:
        key=(r['config']['budget_mode'],r['benchmark']['id'],r['algorithm'],r['seed']);h=lookup[key]
        assert r['benchmark']['expanded']==h['benchmark']['expanded']
        assert r['history'][0]['mean_initial_energy']==h['history'][0]['mean_initial_energy']
        row={'mode':key[0],'benchmark':key[1],'algorithm':key[2],'seed':key[3],
             'hc_energy':h['best']['energy'],'sa_energy':r['best']['energy'],
             'delta_energy_sa_minus_hc':r['best']['energy']-h['best']['energy'],
             'hc_seconds':h['elapsed_seconds'],'sa_seconds':r['elapsed_seconds'],
             'hc_evaluations':h['evaluations'],'sa_evaluations':r['evaluations'],
             'hc_success':h['success'],'sa_success':r['success']}
        rows.append(row);groups[key[:3]].append(row)
    summary=[]
    for key,rs in sorted(groups.items()):
        delta=np.array([r['delta_energy_sa_minus_hc'] for r in rs])
        summary.append({'mode':key[0],'benchmark':key[1],'algorithm':key[2],'seeds':len(rs),
            'mean_hc_energy':float(np.mean([r['hc_energy'] for r in rs])),
            'mean_sa_energy':float(np.mean([r['sa_energy'] for r in rs])),
            'mean_delta':float(delta.mean()),'sd_delta':float(delta.std(ddof=1)),
            'wins':int((delta<0).sum()),'ties':int((delta==0).sum()),'losses':int((delta>0).sum()),
            'mean_hc_seconds':float(np.mean([r['hc_seconds'] for r in rs])),
            'mean_sa_seconds':float(np.mean([r['sa_seconds'] for r in rs]))})
    viz.write_csv(root/'paired_runs.csv',rows);viz.write_csv(root/'paired_summary.csv',summary)
    _,individual,dynamics,standard=viz.summarize(sa)
    viz.write_csv(root/'runs.csv',individual);viz.write_csv(root/'learning_dynamics.csv',dynamics);viz.write_csv(root/'summary.csv',standard)
    merged=[]
    for original in hc+sa:
        r=copy.copy(original);search='sa' if r['config'].get('local_search')=='simulated_annealing' else 'hc'
        r['algorithm']=r['algorithm'] if r['algorithm']=='darwinian' else search+'_'+r['algorithm'];merged.append(r)
    group,_,_,_=viz.summarize(merged);ids=sorted(config['benchmarks'])
    old_algorithms,old_names,old_colors=viz.ALGORITHMS,viz.NAMES,viz.COLORS
    try:
        viz.ALGORITHMS=VARIANTS;viz.NAMES=LABELS;viz.COLORS=COLORS
        for mode in config['budget_modes']:
            viz.convergence(group,mode,ids,figroot);bar_panels(group,mode,ids,figroot)
            viz.learning_plots(group,mode,ids,figroot);paired_plot(rows,mode,ids,figroot)
        export_focus(group,rows,'hp48_02',figroot/'report_hp48_02',config['budget_modes'])
    finally:viz.ALGORITHMS, viz.NAMES,viz.COLORS=old_algorithms,old_names,old_colors
    sa_structures(sa,ids,figroot)
    _,_,_,baseline_summary=viz.summarize(hc)
    viz.write_results(base,hc,baseline_summary,json.loads((base/'manifest.json').read_text()),Path('figures/baseline'))
    report(rows,summary,sa,config,a.baseline,a.sa,a.figures)
    atomic_json(root/'comparison_complete.json',{'paired_trials':len(rows),'figure_pairs':len(list(figroot.rglob('*.png'))),'status':'complete'})
    print(f'PAIRED_COMPARISON_COMPLETE: {len(rows)} HC/SA pairs',flush=True)

if __name__=='__main__': main()
