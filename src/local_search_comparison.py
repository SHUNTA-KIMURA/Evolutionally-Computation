"""Three-way HC/SA/Adam-inspired comparison from completed immutable run data."""
import csv
import copy
import json
from collections import defaultdict
from pathlib import Path
from . import visualization as viz
import matplotlib.pyplot as plt
import numpy as np
from .logging_utils import atomic_json

SEARCHES=('HC','SA','Adam-Momentum')
FOLDERS={'HC':'baseline','SA':'sa','Adam-Momentum':'momentum'}
COLORS={'HC':'#377aa6','SA':'#e08a2c','Adam-Momentum':'#238963'}
ALGOS=('baldwinian','lamarckian');MODES=('generations','evaluations')
NAMES={'baldwinian':'Baldwinian','lamarckian':'Lamarckian'}
ROOT=Path('results/momentum');FIG=Path('figures/hc_sa_momentum')

def load_runs():
    lookup={};all_runs={}
    for search,folder in FOLDERS.items():
        rs=[json.loads(p.read_text()) for p in sorted(Path('results',folder).glob('*/result.json'))]
        all_runs[search]=rs
        for r in rs:
            if r['algorithm'] not in ALGOS:continue
            key=(search,r['config']['budget_mode'],r['algorithm'],r['benchmark']['id'],r['seed'])
            assert key not in lookup
            lookup[key]=r
    return lookup,all_runs

def aggregate(lookup,config):
    rows=[];group=defaultdict(list)
    for mode in config['budget_modes']:
        for bid in config['benchmarks']:
            for algo in config['algorithms']:
                for seed in config['seeds']:
                    rr={s:lookup[(s,mode,algo,bid,seed)] for s in SEARCHES}
                    assert len({r['benchmark']['expanded'] for r in rr.values()})==1
                    assert len({r['history'][0]['mean_initial_energy'] for r in rr.values()})==1
                    assert len({r['history'][0]['best_initial_energy'] for r in rr.values()})==1
                    for field in ('population_size','max_generations','tournament_size','crossover_rate','mutation_rate','elites','local_evaluation_budget','evaluation_budget','stop_on_target'):
                        assert len({r['config'][field] for r in rr.values()})==1,(bid,field)
                    if mode=='evaluations':assert all(r['evaluations']==12000 for r in rr.values())
                    row={'mode':mode,'benchmark':bid,'algorithm':algo,'seed':seed}
                    for short,search in [('hc','HC'),('sa','SA'),('momentum','Adam-Momentum')]:
                        r=rr[search]
                        row.update({f'{short}_energy':r['best']['energy'],f'{short}_seconds':r['elapsed_seconds'],
                            f'{short}_evaluations':r['evaluations'],f'{short}_success':r['success'],
                            f'{short}_target_evaluations':None if r['target'] is None else r['target']['evaluations'],
                            f'{short}_target_generation':None if r['target'] is None else r['target']['generation'],
                            f'{short}_target_seconds':None if r['target'] is None else r['target']['seconds']})
                    row['momentum_minus_hc']=row['momentum_energy']-row['hc_energy']
                    row['momentum_minus_sa']=row['momentum_energy']-row['sa_energy']
                    rows.append(row);group[(mode,bid,algo)].append(row)
    summary=[]
    for key,rs in sorted(group.items()):
        row={'mode':key[0],'benchmark':key[1],'algorithm':key[2],'seeds':len(rs)}
        for short in ('hc','sa','momentum'):
            e=np.array([r[f'{short}_energy'] for r in rs]);t=np.array([r[f'{short}_seconds'] for r in rs])
            row.update({f'{short}_mean_energy':float(e.mean()),f'{short}_sd_energy':float(e.std(ddof=1)),
                        f'{short}_mean_seconds':float(t.mean()),f'{short}_success_rate':float(np.mean([r[f'{short}_success'] for r in rs]))})
        for other in ('hc','sa'):
            d=np.array([r[f'momentum_minus_{other}'] for r in rs])
            row.update({f'momentum_minus_{other}_mean':float(d.mean()),f'momentum_minus_{other}_sd':float(d.std(ddof=1)),
                        f'wins_vs_{other}':int((d<0).sum()),f'ties_vs_{other}':int((d==0).sum()),f'losses_vs_{other}':int((d>0).sum())})
        summary.append(row)
    return rows,summary

def convergence(lookup,ids,seeds,root):
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,algo in enumerate(ALGOS):
        for j,mode in enumerate(MODES):
            ax=axes[i,j];key='generation' if mode=='generations' else 'evaluations'
            xx=np.arange(41) if mode=='generations' else np.linspace(1,12000,241)
            for search in SEARCHES:
                seed_means=np.array([np.mean([viz.step_values(lookup[(search,mode,algo,bid,seed)]['trace'],key,xx) for bid in ids],axis=0) for seed in seeds])
                mean=seed_means.mean(0);sd=seed_means.std(0,ddof=1)
                ax.plot(xx,mean,color=COLORS[search],ls={'HC':'--','SA':'-','Adam-Momentum':'-.'}[search],lw=2,label=search)
                ax.fill_between(xx,mean-sd,mean+sd,color=COLORS[search],alpha=.12)
            ax.set(title=f'{NAMES[algo]} | '+('40 generations' if mode=='generations' else '12,000 evaluations'),
                   xlabel='Generation' if mode=='generations' else 'Energy evaluations',ylabel='Mean best-so-far energy (lower is better)')
            ax.grid(alpha=.16)
    axes[0,0].legend(fontsize=9)
    fig.suptitle('Hill Climbing vs SA vs Adam-inspired Momentum'+(' | '+ids[0] if len(ids)==1 else ' | ten 48-mer sequences'),fontsize=14)
    fig.supxlabel('Shading = sample SD of five seed-wise sequence means; no short debugging sequences in the ten-sequence overview.',fontsize=9)
    viz.save(fig,root,'convergence')

def runtime(rows,root):
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for ax,mode in zip(axes,MODES):
        top=0
        for j,algo in enumerate(ALGOS):
            for k,(short,search) in enumerate([('hc','HC'),('sa','SA'),('momentum','Adam-Momentum')]):
                ss=np.array([np.mean([r[f'{short}_seconds'] for r in rows if r['mode']==mode and r['algorithm']==algo and r['seed']==seed]) for seed in range(5)])
                mean=ss.mean();sd=ss.std(ddof=1);x=j+(k-1)*.25;top=max(top,mean+sd)
                ax.bar(x,mean,width=.23,yerr=sd,capsize=3,color=COLORS[search],label=search if j==0 else None)
                ax.annotate(f'{mean:.2f}',(x,mean+sd),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks((0,1),('Baldwinian','Lamarckian'));ax.set_ylim(0,top*1.2)
        ax.set(title='40 generations' if mode=='generations' else '12,000 energy evaluations',ylabel='Mean wall-clock time (s)');ax.grid(axis='y',alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle('Runtime comparison | ten 48-mer sequences × five seeds',fontsize=14)
    fig.supxlabel('Whiskers: SD of five seed-wise macro means. Includes geometry, memory updates and compressed event logging.',fontsize=9)
    viz.save(fig,root,'runtime')

def differences(rows,ids,root):
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained');extent=0
    for i,mode in enumerate(MODES):
        for j,algo in enumerate(ALGOS):
            ax=axes[i,j]
            for y,bid in enumerate(ids):
                rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark']==bid]
                for shift,field,search in [(-.14,'sa_energy','SA'),(.14,'momentum_energy','Adam-Momentum')]:
                    d=np.array([r[field]-r['hc_energy'] for r in rr]);mean=d.mean();sd=d.std(ddof=1);extent=max(extent,abs(mean)+sd)
                    ax.errorbar(mean,y+shift,xerr=sd,fmt='o',ms=5,color=COLORS[search],capsize=2,lw=1,label=search if y==0 else None)
            ax.axvline(0,color='0.3',ls='--',lw=1);ax.set_yticks(range(10),[f'HP{k}' for k in range(1,11)]);ax.invert_yaxis()
            ax.set(title=f'{NAMES[algo]} | '+('40 generations' if mode=='generations' else '12,000 evaluations'),xlabel='Energy difference from HC (negative is better)');ax.grid(axis='x',alpha=.15)
    for ax in axes.flat:ax.set_xlim(-np.ceil(extent)-.5,np.ceil(extent)+.5)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Paired final-energy differences from Hill Climbing | mean ± sample SD of five seeds',fontsize=14)
    viz.save(fig,root,'paired_energy_differences')

def structures(runs,ids,root):
    from .hp_model import contacts,energy
    for bid in ids:
        fig=plt.figure(figsize=(10,5),layout='constrained')
        for i,algo in enumerate(ALGOS):
            r=min((r for r in runs if r['benchmark']['id']==bid and r['algorithm']==algo),key=lambda r:r['best']['energy'])
            p=np.array(r['best']['points']);seq=r['benchmark']['expanded'];assert energy(seq,r['best']['points'])==r['best']['energy']
            h=np.array([c=='H' for c in seq]);ax=fig.add_subplot(1,2,i+1,projection='3d')
            ax.plot(*p.T,c='0.4',lw=1,label='Backbone');ax.scatter(*p[h].T,c='#d65348',s=40,label='H');ax.scatter(*p[~h].T,c='#5798c6',s=22,label='P')
            for a,b in contacts(seq,r['best']['points']):ax.plot(*p[[a,b]].T,c='#713b8a',ls='--',lw=1)
            ax.plot([],[],[],c='#713b8a',ls='--',label='Nonconsecutive H-H')
            ax.set(title=f'{NAMES[algo]} / Adam-Momentum | E = {r["best"]["energy"]}\n{r["config"]["budget_mode"]}, seed {r["seed"]}',xlabel='x',ylabel='y',zlabel='z')
            center=(p.max(0)+p.min(0))/2;span=max(np.ptp(p,axis=0).max(),1)+1
            ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2);ax.set_zlim(center[2]-span/2,center[2]+span/2);ax.set_box_aspect((1,1,1))
            if i==0:ax.legend(fontsize=7,loc='upper left')
        fig.suptitle(f'{bid}: best observed Adam-inspired structures across both budgets and all seeds')
        viz.save(fig,root,f'structure_{bid}')

def write_report(rows,summary,runs,config):
    lines=['# Adam-inspired Momentum・Hill Climbing・SAの比較','',
        f'Momentum本実験{len(runs)}/260試行が完了。HCベースライン390試行、SA260試行と合わせて本実験910試行。Darwinianを除く同条件3局所探索の比較対象は780試行。','',
        '## 手法の定義','',
        'Momentum-inspiredの定義は一意ではない。ユーザーのAdamを参考にしたいという指定に従い、一次・二次モーメント、バイアス補正、履歴に支持された限定的な悪化受理を組み合わせた。連続パラメータへのAdamそのものではない。','',
        '候補移動の観測報酬を `r=-ΔE` とする。操作ファミリーaごとに、有効な候補を評価するたび（棄却候補も含む）次を更新する。','',
        '```text','m[a] = beta1*m[a] + (1-beta1)*r','v[a] = beta2*v[a] + (1-beta2)*r^2','n[a] += 1',
        'm_hat[a] = m[a] / (1-beta1^n[a])','v_hat[a] = v[a] / (1-beta2^n[a])','s[a] = m_hat[a] / (sqrt(v_hat[a]) + epsilon)','```','',
        'ファミリーはpivotの23回転方向、head endの6方向、corner flipの1種類。位置はファミリー内で共有する。'
        '未観測ファミリーのsは0。完全に指定した各移動の選択重みを `exp(s[a]/tau)` とし、ファミリーをその移動数で重み付けして選び、内部の位置を一様に選ぶ。'
        'これにより初期状態は既存SAと同じ「移動記述に対して一様」になり、ファミリー数の違いによる初期の過度なend/corner優遇を避ける。','',
        '受理判定は当該候補を観測する**前**のsを使う。改善 `ΔE<0` は常に受理する。それ以外は `ΔE<=1`、`s_before>0`、`ΔE<1.5*s_before` をすべて満たす場合に受理する。'
        '同点も正の履歴がある場合のみ受理する。悪化の上限は1操作あたり+1であり、探索全体の累積悪化幅の上限ではない。'
        'この受理式とsoftmax選択は今回定義した離散探索ヒューリスティックであり、Adamの原論文から導かれた式ではない。','',
        '記憶は個体ごとの局所探索開始時にゼロへ戻す。バイアス補正の時刻nもファミリーごとの観測回数であり、元のAdamの全座標共通時刻と異なる。'
        '勾配や連続的な学習率更新は使わず、エネルギー差から操作の有効性を推定する。Adamの収束保証を本探索に適用しない。',
        '探索中の最良構造を返すためLearning Gainは非負。Baldwinianは元の遺伝子を保存し、Lamarckianは最良学習構造を継承する。'
        '停止は局所/全体評価予算または提案上限。SAと同じ最大 `max(1000,200*64)` 提案の上限を設け、全近傍局所最適への到達とは区別する。','',
        '## 同条件の確認','',
        '```json',json.dumps(config,indent=2,ensure_ascii=False),'```','',
        '同じ13配列（論文照合済み48文字10配列＋全探索済みの短い3配列）、seed 0〜4、初期集団30、トーナメント3、交叉0.8、突然変異0.1、エリート2。'
        '局所探索は追加64評価、固定世代は初期集団＋40世代交代、固定評価は局所探索を含む12,000評価。目標到達で早期終了しない。'
        'HC・SAの完了済み生データは変更せず再利用し、共通設定と配列・初期エネルギー統計を機械的に照合した。',
        'beta1=.9、beta2=.999、epsilon=1e-8はAdam原論文Algorithm 1の既定値を参考にした。tau=.5、受理尺度1.5、悪化上限1は本実験用に事前固定した設定。'
        '本比較の結果に基づくチューニングはしていない。パイロット16試行で動作・速度を確認し、同じ局所探索設定で本比較を実施した。','',
        '## 48文字10配列の平均','',
        '各セルは10配列×5 seedの最終最良エネルギーの平均。低いほど良い。','',
        '| Budget | GA | HC E | SA E | Adam-Momentum E | HC s | SA s | Momentum s |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for mode in MODES:
        for algo in ALGOS:
            rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark'].startswith('hp48')]
            energies=[np.mean([r[f'{s}_energy'] for r in rr]) for s in ('hc','sa','momentum')]
            times=[np.mean([r[f'{s}_seconds'] for r in rr]) for s in ('hc','sa','momentum')]
            lines.append(f'| {mode} | {NAMES[algo]} | '+' | '.join(f'{v:.2f}' for v in energies)+' | '+' | '.join(f'{v:.3f}' for v in times)+' |')
    lines+=['','## 配列・seedごとの対比較','',
        'W/T/LはMomentumから見た勝ち/同点/負け。差はMomentum−比較手法で、負が改善。SDは同じ配列の5 seed間の標本標準偏差。','',
        '| Budget | Sequence | GA | HC mean E | SA mean E | Momentum mean E ± SD | Mom−HC ± SD | W/T/L vs HC | Mom−SA ± SD | W/T/L vs SA |',
        '|---|---|---|---:|---:|---:|---:|---|---:|---|']
    for s in summary:
        lines.append(f'| {s["mode"]} | {s["benchmark"]} | {s["algorithm"]} | {s["hc_mean_energy"]:.2f} | {s["sa_mean_energy"]:.2f} | {s["momentum_mean_energy"]:.2f} ± {s["momentum_sd_energy"]:.2f} | {s["momentum_minus_hc_mean"]:+.2f} ± {s["momentum_minus_hc_sd"]:.2f} | {s["wins_vs_hc"]}/{s["ties_vs_hc"]}/{s["losses_vs_hc"]} | {s["momentum_minus_sa_mean"]:+.2f} ± {s["momentum_minus_sa_sd"]:.2f} | {s["wins_vs_sa"]}/{s["ties_vs_sa"]}/{s["losses_vs_sa"]} |')
    lines+=['','## 観察と目標到達','']
    for mode in MODES:
        for algo in ALGOS:
            rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark'].startswith('hp48')]
            for other in ('hc','sa'):
                d=np.array([r[f'momentum_minus_{other}'] for r in rr])
                lines.append(f'- {mode} / {algo} / Momentum対{other.upper()}：平均差{d.mean():+.2f}、50組の勝/同/負={int((d<0).sum())}/{int((d==0).sum())}/{int((d>0).sum())}。')
            lines.append(f'- 目標到達（同じ条件の48文字50試行）：HC={sum(r["hc_success"] for r in rr)}/50、SA={sum(r["sa_success"] for r in rr)}/50、Momentum={sum(r["momentum_success"] for r in rr)}/50。未到達の到達時刻等はnull。')
    ps=[p['local_search'] for r in runs for p in r['final_population']]
    lines+=['',f'最終集団で評価された{len(ps)}個体の学習ログには、+1悪化の受理{sum(p["accepted_uphill"] for p in ps)}回、同点受理{sum(p["accepted_neutral"] for p in ps)}回を記録した。全世代合計ではない。悪化受理を観測したことだけから、真の近傍局所最適から脱出したとは断定しない。','',
        '## 図・生データ・検証','',
        '- `figures/hc_sa_momentum/convergence.png/pdf`：48文字10配列の収束。10配列の平均をseedごとに計算し、5つの平均と標本SDを表示する。',
        '- `runtime`：同じ集計で実時間を比較。候補生成、モーメント更新、圧縮ログのコストを含む。',
        '- `paired_energy_differences`：配列別のSA−HCとMomentum−HC。点は5組の平均、横棒は標本SD。',
        '- `report_hp48_02/convergence`：一つの配列に絞った図。',
        '- `structure_*`：Momentumの各GAでの最良観測構造。',
        '- `results/momentum/triplet_runs.csv` と `triplet_summary.csv`：3手法を同じ配列・seedで対応付けたデータ。',
        '- `result.json` と `events/*.jsonl.gz`：生データ。局所探索の最終モーメント、観測回数、悪化受理時の事前score・ΔE・評価位置も記録。',
        '- `validation.json`：全試行と全生成ログの走査、各世代先頭イベントの親子構造・エネルギーを独立照合。',
        '- `momentum_validation.json`：最終集団と各世代先頭イベントで、保存したm・vからのバイアス補正scoreの再計算、観測数、受理条件、悪化上限を照合。m・vの更新式自体は既知の報酬列を使う単体テストで検証する。','',
        '## 限界','',
        '本方式はAdam-inspiredな適応的操作選択と独自の受理則の組合せであり、Adamそのものの性能比較ではない。'
        '操作選択と悪化受理を同時に導入したため、改善が見られてもどちらの要素に起因するか分離できない。'
        '開始時に記憶をゼロへ戻すため、初期状態が真の近傍局所最適なら全候補の報酬が非正となり、正の履歴を作れず脱出できない。途中で蓄積した改善履歴の余勢を狙う方式で、SAのような無条件の同点受理や熱的な悪化受理は行わない。'
        '操作の位置ごとの記憶を持たず、同じ回転方向を鎖の異なる位置で共有する近似が入る。'
        '局所探索64評価では30種類のファミリーの履歴が疎になり、モーメント推定が不安定になり得る。'
        '5 seed・単一設定・有限予算のため一般的優劣や統計的有意差を主張しない。'
        '3手法は同じPCで逐次実行したが時間帯が異なり、他アプリ負荷や温度は統制していない。Momentumは追加の状態ログを保存するため、時間差にはそのI/Oも含まれる。','',
        '## 再現','',
        '```sh','caffeinate -is /bin/sh scripts/run_momentum.sh','```','',
        '初期化・GA・幾何・HC・SAの凍結済みコアは変更せず、探索関数アダプターで差し替えた。Momentum本体・runner・アダプターのハッシュをfingerprintに追加する。'
        '中断時は既存と同じ世代チェックポイントから再開可能。','',
        '## 出典','',
        'Kingma & Ba, Adam: A Method for Stochastic Optimization, ICLR 2015 / arXiv:1412.6980v9, Algorithm 1. https://arxiv.org/abs/1412.6980 。'
        '原本は `references/adam_1412.6980.pdf`。引用するのは一次・二次モーメントとバイアス補正の考え方であり、今回の離散報酬・選択・受理則は本実装の定義。']
    text='\n'.join(lines)+'\n';Path('RESULTS_MOMENTUM.md').write_text(text)
    body=Path('RESULTS.md').read_text().split('\n<!-- MOMENTUM_EXTENSION -->')[0]
    overall='**全体：HCベースライン390試行＋SA260試行＋Adam-inspired Momentum260試行＝本実験910試行。以下は手法別の実測報告。**'
    if overall not in body:body=body.replace('\n','\n\n'+overall+'\n',1)
    Path('RESULTS.md').write_text(body+'\n<!-- MOMENTUM_EXTENSION -->\n\n'+text.replace('# Adam-inspired Momentum・Hill Climbing・SAの比較','## Adam-inspired Momentum・Hill Climbing・SAの比較',1))

def main():
    FIG.mkdir(parents=True,exist_ok=True);config=json.loads((ROOT/'manifest.json').read_text())['config']
    lookup,all_runs=load_runs();mom=all_runs['Adam-Momentum'];assert len(mom)==260
    rows,summary=aggregate(lookup,config);assert len(rows)==260
    viz.write_csv(ROOT/'triplet_runs.csv',rows);viz.write_csv(ROOT/'triplet_summary.csv',summary)
    _,individual,dynamics,standard=viz.summarize(mom)
    viz.write_csv(ROOT/'runs.csv',individual);viz.write_csv(ROOT/'learning_dynamics.csv',dynamics);viz.write_csv(ROOT/'summary.csv',standard)
    ids=sorted(b for b in config['benchmarks'] if b.startswith('hp48'));long_rows=[r for r in rows if r['benchmark'] in ids]
    convergence(lookup,ids,config['seeds'],FIG);runtime(long_rows,FIG);differences(long_rows,ids,FIG)
    focus=FIG/'report_hp48_02';focus.mkdir(exist_ok=True);convergence(lookup,['hp48_02'],config['seeds'],focus)
    # Existing generic diagnostics accept six named learning variants.
    merged=[];variants=[];labels={};colors={}
    for search in SEARCHES:
        for algo in ALGOS:
            variant=search+'_'+algo;variants.append(variant);labels[variant]=NAMES[algo]+' / '+search
            colors[variant]=plt.get_cmap('tab10')(len(variants)-1)
        for original in all_runs[search]:
            if original['algorithm'] not in ALGOS:continue
            r=copy.copy(original);r['algorithm']=search+'_'+original['algorithm'];merged.append(r)
    groups,_,_,_=viz.summarize(merged);old=viz.ALGORITHMS,viz.NAMES,viz.COLORS
    try:
        viz.ALGORITHMS=tuple(variants);viz.NAMES=labels;viz.COLORS=colors
        for mode in MODES:
            viz.convergence(groups,mode,config['benchmarks'],FIG)
            viz.learning_plots(groups,mode,config['benchmarks'],FIG)
    finally:viz.ALGORITHMS,viz.NAMES,viz.COLORS=old
    structures(mom,config['benchmarks'],FIG);write_report(rows,summary,mom,config)
    atomic_json(ROOT/'comparison_complete.json',{'status':'complete','triplets':260,'figure_pairs':len(list(FIG.rglob('*.png')))})
    print('THREE_WAY_COMPARISON_COMPLETE: 260 HC/SA/Momentum triplets',flush=True)

if __name__=='__main__':main()
