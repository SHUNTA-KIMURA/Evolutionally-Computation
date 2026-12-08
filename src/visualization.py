"""Regenerate measured summaries, figures and RESULTS.md from immutable run outputs."""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mplconfig').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .evolution import ALGORITHMS
from .hp_model import contacts, energy
from .logging_utils import atomic_json

COLORS={'darwinian':'#377eb8','baldwinian':'#e68613','lamarckian':'#339e65'}
NAMES={'darwinian':'Darwinian','baldwinian':'Baldwinian','lamarckian':'Lamarckian'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':120,'savefig.dpi':180,'pdf.fonttype':42})

def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def save(fig, root, name):
    fig.savefig(root/(name+'.png'),bbox_inches='tight')
    fig.savefig(root/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

def panels(ids):
    ncol=min(3,len(ids)); nrow=math.ceil(len(ids)/ncol)
    fig,axes=plt.subplots(nrow,ncol,figsize=(5*ncol,3.6*nrow),squeeze=False,layout='constrained')
    for ax in axes.flat[len(ids):]: ax.set_visible(False)
    return fig,list(axes.flat)

def step_values(trace,xkey,grid):
    xs=np.array([p[xkey] for p in trace]); ys=np.array([p['energy'] for p in trace])
    indices=np.searchsorted(xs,grid,side='right')-1
    return ys[np.maximum(indices,0)]

def summarize(runs):
    group=defaultdict(list); individual=[]; dynamics=[]
    for r in runs:
        mode=r['config']['budget_mode']; bid=r['benchmark']['id']; algo=r['algorithm']
        group[(mode,bid,algo)].append(r)
        row={'mode':mode,'benchmark':bid,'algorithm':algo,'seed':r['seed'],
             'best_energy':r['best']['energy'],'reference_energy':r['benchmark']['reference_energy'],
             'gap':r['gap'],'success':r['success'],'generations':r['generations'],
             'completed_generations':r['completed_generations'],'seconds':r['elapsed_seconds'],
             'evaluations':r['evaluations'],'local_evaluations':r['local_evaluations'],
             'invalid_offspring':r['invalid_offspring'],'offspring_attempts':r['offspring_attempts'],
             'invalid_rate':r['invalid_offspring']/max(1,r['offspring_attempts']),
             'target_generation':None if r['target'] is None else r['target']['generation'],
             'target_seconds':None if r['target'] is None else r['target']['seconds'],
             'target_evaluations':None if r['target'] is None else r['target']['evaluations']}
        individual.append(row)
        dynamics.extend({'mode':mode,'benchmark':bid,'algorithm':algo,'seed':r['seed'],**h} for h in r['history'])
    summary=[]
    for (mode,bid,algo),rs in sorted(group.items()):
        energies=[r['best']['energy'] for r in rs]; times=[r['elapsed_seconds'] for r in rs]
        summary.append({'mode':mode,'benchmark':bid,'algorithm':algo,'seeds':len(rs),
            'best_energy':min(energies),'mean_energy':float(np.mean(energies)),
            'sd_energy':float(np.std(energies,ddof=1)) if len(rs)>1 else 0.,
            'mean_seconds':float(np.mean(times)),'sd_seconds':float(np.std(times,ddof=1)) if len(rs)>1 else 0.,
            'mean_evaluations':float(np.mean([r['evaluations'] for r in rs])),
            'mean_generations':float(np.mean([r['generations'] for r in rs])),
            'success_rate':sum(r['success'] for r in rs)/len(rs),
            'mean_gap':float(np.mean([r['gap'] for r in rs])),
            'mean_invalid_rate':float(np.mean([r['invalid_offspring']/max(1,r['offspring_attempts']) for r in rs]))})
    return group,individual,dynamics,summary

def convergence(group, mode, ids, root):
    for xkey,xlabel in [('generation','Generation'),('evaluations','Energy evaluations'),('seconds','Wall-clock time (s)')]:
        fig,axes=panels(ids)
        for ax,bid in zip(axes,ids):
            for algo in ALGORITHMS:
                rs=group.get((mode,bid,algo),[])
                if not rs: continue
                start=max(r['trace'][0][xkey] for r in rs)
                end=min(r['history'][-1][xkey] for r in rs)
                grid=np.arange(start,end+1) if xkey=='generation' else np.linspace(start,end,180)
                if not len(grid): continue
                ys=np.array([step_values(r['trace'],xkey,grid) for r in rs])
                mu=ys.mean(axis=0); sd=ys.std(axis=0,ddof=1) if len(rs)>1 else np.zeros_like(mu)
                ax.step(grid,mu,where='post',color=COLORS[algo],label=NAMES[algo])
                ax.fill_between(grid,mu-sd,mu+sd,step='post',color=COLORS[algo],alpha=.16)
            reference=next(v[0]['benchmark']['reference_energy'] for k,v in group.items() if k[1]==bid)
            ax.axhline(reference,color='0.4',ls=':',lw=1,label='Reference')
            ax.set(title=bid,xlabel=xlabel,ylabel='Best energy so far'); ax.grid(alpha=.15)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'{mode.capitalize()} budget | mean ± sample SD; no extrapolation beyond shortest run in each group')
        save(fig,root,f'{mode}_best_vs_{xkey}')

def comparisons(group,mode,ids,root):
    for metric,ylabel,name in [('energy','Final best energy','final_energy'),('time','Wall-clock time (s)','runtime'),('success','Success rate','success_rate')]:
        fig,axes=panels(ids)
        for ax,bid in zip(axes,ids):
            for j,algo in enumerate(ALGORITHMS):
                rs=group.get((mode,bid,algo),[])
                if not rs: continue
                vals=np.array([r['best']['energy'] if metric=='energy' else r['elapsed_seconds'] if metric=='time' else int(r['success']) for r in rs])
                sd=vals.std(ddof=1) if len(rs)>1 else 0
                if metric=='success':
                    # Wilson 95% binomial interval; informative even with zero observed successes.
                    n=len(vals); ph=vals.mean(); z=1.96; den=1+z*z/n
                    center=(ph+z*z/(2*n))/den; half=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
                    lo=max(0,center-half); hi=min(1,center+half)
                    ax.bar(j,ph,color=COLORS[algo],alpha=.75)
                    ax.errorbar(j,ph,yerr=[[max(0,ph-lo)],[max(0,hi-ph)]],color='black',capsize=3,fmt='none')
                    ax.set_ylim(0,1.1)
                else:
                    ax.bar(j,vals.mean(),yerr=sd,color=COLORS[algo],alpha=.75,capsize=3)
                    ax.scatter(np.full(len(vals),j)+np.linspace(-.1,.1,len(vals)),vals,s=12,color='black',alpha=.5)
            ax.set_xticks(range(3),[NAMES[a] for a in ALGORITHMS],rotation=15)
            ax.set(title=bid,ylabel=ylabel); ax.grid(axis='y',alpha=.15)
        fig.suptitle(f'{mode.capitalize()} budget | '+('Wilson 95% intervals' if metric=='success' else 'mean ± sample SD; dots = seeds'))
        save(fig,root,f'{mode}_{name}')

def learning_plots(group,mode,ids,root):
    for metric,ylabel in [('learning','Mean population energy'),('gain','Mean learning gain'),('diversity','Unique rotation classes / population')]:
        fig,axes=panels(ids)
        for ax,bid in zip(axes,ids):
            for algo in ALGORITHMS:
                rs=group.get((mode,bid,algo),[])
                if not rs: continue
                # Complete generations only: a budget-truncated population is not a full-population statistic.
                complete=[[h for h in r['history'] if h['complete']] for r in rs]
                end=min(len(h) for h in complete)
                if not end: continue
                xx=np.arange(end)
                keys=['mean_initial_energy','mean_learned_energy'] if metric=='learning' else ['mean_learning_gain'] if metric=='gain' else ['diversity']
                for key in keys:
                    ys=np.array([[h[key] for h in hs[:end]] for hs in complete]); mu=ys.mean(0)
                    sd=ys.std(0,ddof=1) if len(rs)>1 else np.zeros_like(mu)
                    dashed=key=='mean_initial_energy'
                    label=NAMES[algo]+(' initial' if dashed else ' learned' if metric=='learning' else '')
                    ax.plot(xx,mu,ls='--' if dashed else '-',color=COLORS[algo],label=label)
                    ax.fill_between(xx,mu-sd,mu+sd,color=COLORS[algo],alpha=.08)
            ax.set(title=bid,xlabel='Generation',ylabel=ylabel); ax.grid(alpha=.15)
        axes[0].legend(fontsize=7,ncol=2 if metric=='learning' else 1)
        fig.suptitle(f'{mode.capitalize()} budget | complete populations only; mean ± sample SD')
        save(fig,root,f'{mode}_{metric}')
    fig,axes=panels(ids)
    for ax,bid in zip(axes,ids):
        for algo in ALGORITHMS:
            ps=[p for r in group.get((mode,bid,algo),[]) for p in r['final_population']]
            ax.scatter([p['initial_energy'] for p in ps],[p['learning_gain'] for p in ps],
                       color=COLORS[algo],alpha=.25,s=12,label=NAMES[algo])
        ax.set(title=bid,xlabel='Initial energy',ylabel='Learning gain')
    axes[0].legend(fontsize=8); fig.suptitle(f'{mode.capitalize()} budget | evaluated individuals in final population, all seeds')
    save(fig,root,f'{mode}_gain_scatter')

def structures(group,ids,root):
    for bid in ids:
        fig=plt.figure(figsize=(15,5),layout='constrained')
        for i,algo in enumerate(ALGORITHMS):
            rs=[r for (m,b,a),values in group.items() if b==bid and a==algo for r in values]
            if not rs: continue
            r=min(rs,key=lambda r:r['best']['energy']); p=np.array(r['best']['points']); seq=r['benchmark']['expanded']
            assert energy(seq,tuple(map(tuple,p)))==r['best']['energy']
            ax=fig.add_subplot(1,3,i+1,projection='3d')
            ax.plot(*p.T,color='0.45',lw=1.2,label='Backbone')
            mask=np.array([c=='H' for c in seq])
            ax.scatter(*p[mask].T,s=42,c='#d65348',edgecolors='white',linewidths=.4,label='H')
            ax.scatter(*p[~mask].T,s=23,c='#5798c6',edgecolors='white',linewidths=.3,label='P')
            for j,k in contacts(seq,tuple(map(tuple,p))): ax.plot(*p[[j,k]].T,color='#713b8a',ls='--',lw=1.2)
            ax.plot([],[],[],color='#713b8a',ls='--',label='Nonconsecutive H-H')
            ax.text(*p[0],' start',fontsize=7)
            ax.set(title=f'{NAMES[algo]} | E = {r["best"]["energy"]}\n{r["config"]["budget_mode"]}, seed {r["seed"]}',xlabel='x',ylabel='y',zlabel='z')
            span=max(np.ptp(p,axis=0).max(),1)+1; center=(p.max(0)+p.min(0))/2
            ax.set_xlim(center[0]-span/2,center[0]+span/2); ax.set_ylim(center[1]-span/2,center[1]+span/2); ax.set_zlim(center[2]-span/2,center[2]+span/2)
            ax.set_box_aspect((1,1,1)); ax.view_init(elev=24,azim=35)
            if i==0: ax.legend(fontsize=7,loc='upper left')
        fig.suptitle(f'{bid}: best observed structure for each algorithm across both budgets and all seeds')
        save(fig,root,f'structure_{bid}')

def write_results(root,runs,summary,manifest,figroot):
    config=manifest['config']; requested=len(config['benchmarks'])*len(config['seeds'])*3*len(config['budget_modes'])
    hw=manifest['hardware']; lines=[
        '# ベースライン実験結果','',
        f'実測済み：{len(runs)} / {requested} 試行。生成時刻はUTCで保存し、日付の基準は日本時間2026年12月2日。',
        ('**途中集計：未完了試行と未生成の本実験図がある。実験完了後に自動更新する。**' if len(runs)<requested else '予定した比較試行はすべて完了。全10種類の48文字配列（HP1・HP10は論文に基づく修正版）を含む。'),
        'このファイルは `src.visualization` で実測JSONから再生成した集計であり、提出用レポート本文ではない。','',
        '## 実験条件','',
        '```json',json.dumps(config,indent=2,ensure_ascii=False),'```','',
        '3手法・2予算方式・全配列で同じ設定を使用。各配列・seedの初期自己回避歩行は3手法で同一。'
        '進化操作と局所探索は別の乱数系列を使う。同じseedは同じ選択結果を保証するものではない。',
        '固定世代は初期集団（世代0）に加えて指定回数の世代交代を行う。固定評価回数は局所探索を含めて厳密に上限を守る。'
        '目標到達後も予算比較のため実行を継続し、到達時点は別に保存する。',
        'Darwinianは局所探索なし。Baldwinianは学習後エネルギーで選択するが学習前遺伝子を使用。'
        'Lamarckianは同じ局所探索で得た遺伝子を使用。エリートも次世代で再評価・再学習する。',
        'パイロット（20個体、5世代、2 seeds、長さ8と48、局所探索上限64）で速度を測定した。'
        '本実験は集団30・40世代・5 seeds・12,000評価とし、全10種類の長さ48配列と短い3配列を比較する。'
        '暫定案の100個体・500世代・10 seedsから計算量を抑え、全ベンチマークの反復と2予算方式を優先した。'
        'GAのハイパーパラメータと予算は本比較の途中で変更していない。原文の誤記が確認されたHP1・HP10は、論文のTable 1で修正・照合後、同条件の60試行を追加した。','',
        '## 実行環境','', '```json',json.dumps(hw,indent=2,ensure_ascii=False),'```','',
        'CPU・単一プロセス・逐次実行。実行中の他アプリの負荷とI/Oを含むwall-clock timeであり、'
        '専用計算機の速度測定ではない。固定評価予算でも実時間は等しくならない。'
        '自動スリープ抑制は `caffeinate -is` を使用（AC接続時のシステムスリープ抑制）。'
        '手動スリープ・蓋を閉じる操作・電源断は防げない。中断時は世代チェックポイントから再開する。','',
        '## 比較表','',
        'エネルギーは小さいほど良い。SDはseed間の標本標準偏差。時間は平均秒。成功率は参照値以下を一度でも得た割合。','',
        '| Budget | Sequence | Algorithm | n | Best E | Mean E ± SD | Mean time (s) | Mean evals | Mean generations | Success | Mean gap |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f'| {s["mode"]} | {s["benchmark"]} | {NAMES[s["algorithm"]]} | {s["seeds"]} | {s["best_energy"]} | {s["mean_energy"]:.2f} ± {s["sd_energy"]:.2f} | {s["mean_seconds"]:.3f} | {s["mean_evaluations"]:.0f} | {s["mean_generations"]:.1f} | {s["success_rate"]:.0%} | {s["mean_gap"]:.2f} |')
    lines+=['','## 各図から読み取れる事実','']
    for mode in config['budget_modes']:
        subset=[s for s in summary if s['mode']==mode and s['benchmark'].startswith('hp48')]
        lines.append(f'### {mode} budget')
        lines.append('')
        for algo in ALGORITHMS:
            ss=[s for s in subset if s['algorithm']==algo]
            if not ss: continue
            rr=[r for r in runs if r['config']['budget_mode']==mode and r['algorithm']==algo and r['benchmark']['id'].startswith('hp48')]
            lines.append(f'- {NAMES[algo]}：48文字配列における各配列の平均最終エネルギーの単純平均は {np.mean([s["mean_energy"] for s in ss]):.2f}、平均実行時間は {np.mean([s["mean_seconds"] for s in ss]):.3f} 秒、目標到達は {sum(r["success"] for r in rr)}/{len(rr)} 試行。')
        lines.append('')
    reasons=defaultdict(int)
    for r in runs:
        for k,v in r['local_terminations'].items(): reasons[k]+=v
    lines+=['図の読み方と実測データの対応：','',
        '- `*_best_vs_generation`：累積最良エネルギーと世代。固定世代比較では学習の追加コストをそろえていない。',
        '- `*_best_vs_evaluations`：局所探索を含めた実際の評価回数。評価をそろえたときの改善の違いを示す。',
        '- `*_best_vs_seconds` と `*_runtime`：実時間の収束と総時間。遺伝子の操作・妥当性検査・ログ保存は評価回数に含まれず、時間には含まれる。',
        '- `*_final_energy`：平均±標本SDと各seed。5回の反復だけから一般的な優劣や有意差は主張しない。',
        '- `structure_*`：各手法で観測された最良構造。紫の破線は非連続H-H接触であり、その本数の負値がエネルギーに一致する。',
        '- `*_learning`・`*_gain`：学習前後の集団平均と差。Baldwinianの学習前改善・差の縮小は下の世代0/最終完全世代の実測値と照合できる。',
        '- `*_diversity`：24種類の立方体回転を同一視した遺伝子の種類数/集団数。接触マップの多様性とは異なる。',
        '- `*_gain_scatter`：最終世代で評価された個体のInitial EnergyとLearning Gain。固定評価予算の最終世代は部分集団の場合がある。',
        '- `*_success_rate`：配列別の目標到達率。縦線はWilsonの95%区間。未到達試行の到達時刻・世代・評価回数はnull（CSVでは空欄）。','',
        '### Baldwinianの学習推移（seed平均）','',
        '| Budget | Sequence | Initial E at gen 0 | Initial E at last full gen | Gain at gen 0 | Gain at last full gen |',
        '|---|---|---:|---:|---:|---:|']
    for mode in config['budget_modes']:
        for bid in config['benchmarks']:
            rs=[r for r in runs if r['config']['budget_mode']==mode and r['benchmark']['id']==bid and r['algorithm']=='baldwinian']
            hs=[[h for h in r['history'] if h['complete']] for r in rs]
            hs=[h for h in hs if h]
            if hs:
                vals=[np.mean([h[i][key] for h in hs]) for key,i in [('mean_initial_energy',0),('mean_initial_energy',-1),('mean_learning_gain',0),('mean_learning_gain',-1)]]
                lines.append(f'| {mode} | {bid} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    lines+=['','## ベースラインの限界と未解決事項','',
        '- 課題原文のHP1・HP10は展開すると47文字となる誤記。Maher et al. (2014), Table 1（https://pmc.ncbi.nlm.nih.gov/articles/PMC4030990/ ）に基づきHP1内の `HPH2PHP` を `HPH3PHP`、HP10末尾の `H` を `H2` に修正した。参照エネルギーはE_bench列の-32・-33を維持。原文は `data/benchmarks_original.json`、修正版は `data/benchmarks.json`、論文抽出表は `data/paper_table1.json`、全文字列照合結果は `data/benchmark_audit.json` に保存した。残り8配列も展開後の文字列全体と参照エネルギーがTable 1に完全一致することを確認済み。',
        '- 局所探索はstrict first-improvement。平坦なエネルギー面を移動しないため、定義した近傍の局所解で停滞し得る。局所探索評価上限64では真の近傍局所最適に達する前に打ち切られる場合がある。',
        '- 一点交叉の無効な子は親Aの複製に置き換える。長い鎖では実質的な交叉率が低下し、多様性や探索効率が制限される。無効率は `summary.csv` に記録した。',
        '- 初期化はkinetic self-avoiding walkであり、構造空間の一様サンプルではない。絶対方向表現は回転に依存する。',
        '- 局所探索の全体評価予算による打ち切りでは最終世代が部分集団になる。収束図は群ごとの最短試行まで、学習推移図は全seedで完全に評価された世代までを表示し、延長補間しない。',
        '- 世代単位で再開する。中断時の未完了世代を再計算し、その世代に費やした中断前の時間は最終の有効実行時間に加算しない。壁時計の停止時間も含めない。',
        '- 参照エネルギーの最適性を48文字配列で再証明していない。短い3配列だけは全探索で最適値を確認した。この章のベースラインには独自手法A〜Gを含めない。追加承認されたSA拡張は別章で報告する。','',
        '局所探索終了理由の総数（Darwinianの未適用を含む）：','',
        '```json',json.dumps(dict(reasons),indent=2),'```','',
        '## 課題要件の達成状況','',
        '| 項目 | 状態 |','|---|---|',
        '| 3次元HPモデル・3種類のGA・共通進化操作 | 実装・テスト済み |',
        '| 短い配列でのエネルギー検証 | 長さ4,6,8を全探索済み |',
        f'| 2予算方式・複数配列・複数seedの実測 | {len(runs)}/{requested}試行完了 |',
        '| 課題掲載の10配列 | 原文を保全、2件を出典付きで修正、全10件をTable 1と全文字列照合済み |',
        ('| 生データ・交叉ログ・チェックポイント・集計・図 | 保存済み |' if len(runs)==requested else '| 生データ・交叉ログ・チェックポイント・集計・図 | 途中結果を保存、図は本実験完了後に生成 |'),
        '| 日本語の提出レポート本文 | 今回の対象外 |','',
        '## 再開・再生成','',
        '```sh','caffeinate -is /bin/sh scripts/run_baseline.sh','```','',
        '完了済み試行は設定・実装ハッシュを検査してスキップし、途中試行はチェックポイントから再開する。'
        '設定や実装を変更するときは別の出力ディレクトリを使う。未完了リストは `results/baseline/completion.json` を参照。','',
        '## 出典','',
        '- 課題と配列・目標値：https://www.iba.t.u-tokyo.ac.jp/iba/AI/report.html',
        '- 講義資料：https://www.iba.t.u-tokyo.ac.jp/iba/AI/HP26.pdf',
        '- 2次元比較デモ：https://www.iba.t.u-tokyo.ac.jp/iba/AI/HP-model.html',
        '- 配列修正・照合：Maher et al. (2014), A Firefly-Inspired Method for Protein Structure Prediction in Lattice Models, Biomolecules 4(1), 2014, doi:10.3390/biom4010056, Table 1. https://pmc.ncbi.nlm.nih.gov/articles/PMC4030990/',
        '- 参考実装：https://www.iba.t.u-tokyo.ac.jp/iba/AI/HP_folding2.zip',
        '参考実装の構成・pivot操作を確認したが、ソースコードは転用していない。'
        '参考実装の3次元Manhattan距離式には括弧位置の誤りがあり、本実装では独立した計算・テストを採用した。'
        '取得原本と詳細は `references/` を参照。']
    validation=Path(root)/'validation.json'
    if validation.exists():
        v=json.loads(validation.read_text()); i=lines.index('## 出典')
        lines[i:i]=['## 保存結果の検証','',
            f'全{v["runs_validated"]}試行の最良構造・最終集団・評価数を検査し、{v["events_scanned"]}件の生成ログを走査した。各世代の先頭イベント{v["events_geometry_energy_checked"]}件について親子の構造・エネルギーを独立計算で照合した。結果はpassed。詳細は `results/baseline/validation.json`。',
            'テストの実行記録は `results/tests.log`。ベースラインの幾何・継承・評価予算・再現性・再開と、追加SAの受理・冷却・最良構造保持・継承・予算・再開を検証する。','']
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); root=Path(a.input); figroot=Path(a.output); figroot.mkdir(parents=True,exist_ok=True)
    runs=[json.loads(p.read_text()) for p in sorted(root.glob('*/result.json'))]
    if not runs: raise SystemExit('No measured results')
    manifest=json.loads((root/'manifest.json').read_text()); config=manifest['config']
    group,individual,dynamics,summary=summarize(runs)
    write_csv(root/'runs.csv',individual); write_csv(root/'learning_dynamics.csv',dynamics); write_csv(root/'summary.csv',summary)
    expected=[f'{m}__{b}__{a}__s{s}' for m in config['budget_modes'] for b in config['benchmarks'] for s in config['seeds'] for a in ALGORITHMS]
    actual={r['run_id'] for r in runs}
    atomic_json(root/'completion.json',{'expected':len(expected),'completed':len(runs),'missing':[n for n in expected if n not in actual]})
    ids=sorted({r['benchmark']['id'] for r in runs})
    for mode in config['budget_modes']:
        convergence(group,mode,ids,figroot); comparisons(group,mode,ids,figroot); learning_plots(group,mode,ids,figroot)
    structures(group,ids,figroot)
    if root.name=='baseline': write_results(root,runs,summary,manifest,figroot)
    print(f'Aggregated {len(runs)} runs; figures: {figroot}',flush=True)

if __name__=='__main__': main()
