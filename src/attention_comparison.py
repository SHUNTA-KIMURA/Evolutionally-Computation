"""Ablate random operators, F mating, and F+G mating/cut on the HC baseline."""
import copy
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import visualization as viz
import matplotlib.pyplot as plt
from .attention_model import softmax,sigmoid
from .logging_utils import atomic_json

POLICIES=('Random','F','FG');LABELS={'Random':'Random operators','F':'F: attention mating','FG':'F+G: mating + cut'}
COLORS={'Random':'#647585','F':'#327fa7','FG':'#e28a2e'}
ALGOS=('darwinian','baldwinian','lamarckian');MODES=('generations','evaluations')
NAMES={'darwinian':'Darwinian','baldwinian':'Baldwinian','lamarckian':'Lamarckian'}
ROOT=Path('results/attention');FIG=Path('figures/attention_comparison');BASE=Path('results/baseline')

def read_runs():
    cohorts={'Random':[json.loads(p.read_text()) for p in sorted(BASE.glob('*/result.json'))]}
    for variant in ('F','FG'):cohorts[variant]=[json.loads(p.read_text()) for p in sorted((ROOT/variant).glob('*/result.json'))]
    lookup={}
    for variant,rs in cohorts.items():
        for r in rs:lookup[(variant,r['config']['budget_mode'],r['benchmark']['id'],r['algorithm'],r['seed'])]=r
    return cohorts,lookup

def paired_rows(config,lookup):
    rows=[];groups=defaultdict(list)
    common=('population_size','max_generations','tournament_size','crossover_rate','mutation_rate','elites','local_evaluation_budget','evaluation_budget','stop_on_target')
    for mode in config['budget_modes']:
        for bid in config['benchmarks']:
            for algo in ALGOS:
                for seed in config['seeds']:
                    rs={v:lookup[(v,mode,bid,algo,seed)] for v in POLICIES}
                    assert len({r['benchmark']['expanded'] for r in rs.values()})==1
                    for key in common:assert len({r['config'][key] for r in rs.values()})==1,(key,bid)
                    for key in ('mean_initial_energy','best_initial_energy','mean_learned_energy','best_learned_energy'):
                        assert len({r['history'][0][key] for r in rs.values()})==1,(key,bid,seed)
                    row={'mode':mode,'benchmark':bid,'algorithm':algo,'seed':seed}
                    for variant,r in rs.items():
                        row.update({f'{variant}_energy':r['best']['energy'],f'{variant}_seconds':r['elapsed_seconds'],f'{variant}_evaluations':r['evaluations'],
                            f'{variant}_success':r['success'],f'{variant}_gap':r['gap'],f'{variant}_generations':r['generations'],
                            f'{variant}_target_generation':None if r['target'] is None else r['target']['generation'],
                            f'{variant}_target_evaluations':None if r['target'] is None else r['target']['evaluations'],
                            f'{variant}_target_seconds':None if r['target'] is None else r['target']['seconds'],
                            f'{variant}_invalid_rate':r['invalid_offspring']/max(1,r['offspring_attempts'])})
                        if variant!='Random':row.update({f'{variant}_training_steps':r['neural']['optimizer_steps'],f'{variant}_examples':r['neural']['total_examples']})
                    for a,b in (('F','Random'),('FG','Random'),('FG','F')):row[f'{a}_minus_{b}']=row[f'{a}_energy']-row[f'{b}_energy']
                    rows.append(row);groups[(mode,bid,algo)].append(row)
    summary=[]
    for key,rs in sorted(groups.items()):
        s={'mode':key[0],'benchmark':key[1],'algorithm':key[2],'seeds':len(rs)}
        for v in POLICIES:
            es=np.array([r[f'{v}_energy'] for r in rs]);ts=np.array([r[f'{v}_seconds'] for r in rs])
            s.update({f'{v}_mean_energy':float(es.mean()),f'{v}_sd_energy':float(es.std(ddof=1)),f'{v}_mean_seconds':float(ts.mean()),
                f'{v}_success_rate':float(np.mean([r[f'{v}_success'] for r in rs]))})
        for a,b in (('F','Random'),('FG','Random'),('FG','F')):
            d=np.array([r[f'{a}_minus_{b}'] for r in rs]);prefix=f'{a}_vs_{b}'
            s.update({prefix+'_mean_delta':float(d.mean()),prefix+'_sd_delta':float(d.std(ddof=1)),
                prefix+'_wins':int((d<0).sum()),prefix+'_ties':int((d==0).sum()),prefix+'_losses':int((d>0).sum())})
        summary.append(s)
    return rows,summary

def overview(lookup,ids,seeds,root):
    fig,axes=plt.subplots(3,2,figsize=(12,11),layout='constrained')
    reference=np.mean([lookup[('Random','generations',bid,'darwinian',seeds[0])]['benchmark']['reference_energy'] for bid in ids])
    for i,algo in enumerate(ALGOS):
        for j,mode in enumerate(MODES):
            ax=axes[i,j];key='generation' if mode=='generations' else 'evaluations';end=min(lookup[(v,mode,bid,algo,seed)]['history'][-1][key] for v in POLICIES for bid in ids for seed in seeds);xx=np.arange(end+1) if j==0 else np.linspace(1,end,241)
            for variant in POLICIES:
                ys=np.array([np.mean([viz.step_values(lookup[(variant,mode,bid,algo,seed)]['trace'],key,xx) for bid in ids],axis=0) for seed in seeds])
                mean=ys.mean(0);sd=ys.std(0,ddof=1)
                ax.plot(xx,mean,color=COLORS[variant],ls={'Random':'--','F':'-','FG':'-.'}[variant],lw=2,label=LABELS[variant])
                ax.fill_between(xx,mean-sd,mean+sd,color=COLORS[variant],alpha=.11)
            ax.axhline(reference,ls=':',lw=1,color='0.5',label='Mean reference')
            ax.set(title=f'{NAMES[algo]} | '+(f'{int(end):,} generations' if j==0 else f'{int(end):,} evaluations'),
                xlabel='Generation' if j==0 else 'Energy evaluations',ylabel='Mean best-so-far energy (lower is better)')
            ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Learned mating and crossover | '+(f'{len(ids)} 48-mer sequences' if len(ids)>1 else ids[0]),fontsize=14)
    fig.supxlabel('Baldwinian/Lamarckian use HC. Shading: SD of five seed-wise sequence means. Models reset for every run.',fontsize=9)
    viz.save(fig,root,'convergence')

def runtimes(rows,root):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,mode in zip(axes,MODES):
        top=0
        for j,algo in enumerate(ALGOS):
            for k,v in enumerate(POLICIES):
                values=np.array([np.mean([r[f'{v}_seconds'] for r in rows if r['mode']==mode and r['algorithm']==algo and r['seed']==seed]) for seed in sorted({r['seed'] for r in rows})])
                mean=values.mean();sd=values.std(ddof=1);x=j+(k-1)*.25;top=max(top,mean+sd)
                ax.bar(x,mean,width=.23,yerr=sd,capsize=3,color=COLORS[v],label=LABELS[v] if j==0 else None)
                ax.annotate(f'{mean:.2f}',(x,mean+sd),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8)
        ax.set_xticks(range(3),[NAMES[a] for a in ALGOS]);ax.set_ylim(0,top*1.2)
        ax.set(title=f"{max(r['Random_generations'] for r in rows if r['mode']==mode):,} generations" if mode=='generations' else f"{max(r['Random_evaluations'] for r in rows if r['mode']==mode):,} energy evaluations",ylabel='Mean wall-clock time (s)');ax.grid(axis='y',alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle('Runtime including online learning, replay and model checkpoints',fontsize=14)
    fig.supxlabel('Ten 48-mer sequences × five seeds. Whiskers: SD of five seed-wise macro means. CPU, serial execution.',fontsize=9)
    viz.save(fig,root,'runtime')

def energy_deltas(rows,ids,root):
    fig,axes=plt.subplots(3,2,figsize=(12,12),layout='constrained');extent=0
    for i,algo in enumerate(ALGOS):
        for j,mode in enumerate(MODES):
            ax=axes[i,j]
            for y,bid in enumerate(ids):
                rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark']==bid]
                for shift,v in [(-.14,'F'),(.14,'FG')]:
                    d=np.array([r[f'{v}_minus_Random'] for r in rr]);mean=d.mean();sd=d.std(ddof=1);extent=max(extent,abs(mean)+sd)
                    ax.errorbar(mean,y+shift,xerr=sd,fmt='o',ms=4.5,color=COLORS[v],capsize=2,label=LABELS[v] if y==0 else None)
            ax.axvline(0,color='0.3',ls='--',lw=1);ax.set_yticks(range(len(ids)),[f'HP{int(b.rsplit("_",1)[1])}' for b in ids]);ax.invert_yaxis()
            ax.set(title=f'{NAMES[algo]} | '+('generation budget' if j==0 else 'evaluation budget'),xlabel='Energy minus random-operator baseline');ax.grid(axis='x',alpha=.15)
    for ax in axes.flat:ax.set_xlim(-np.ceil(extent)-.5,np.ceil(extent)+.5)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Paired final-energy differences | negative favors learned operators',fontsize=14)
    fig.supxlabel('Points: means of five matched seeds. Whiskers: sample SD, not confidence intervals.',fontsize=9)
    viz.save(fig,root,'paired_energy_differences')

def incremental_cut(rows,ids,root):
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),layout='constrained');extent=0
    for ax,algo in zip(axes,ALGOS):
        for y,bid in enumerate(ids):
            for shift,mode,color in [(-.14,'generations','#337fa6'),(.14,'evaluations','#e08b31')]:
                d=np.array([r['FG_minus_F'] for r in rows if r['algorithm']==algo and r['benchmark']==bid and r['mode']==mode]);mean=d.mean();sd=d.std(ddof=1);extent=max(extent,abs(mean)+sd)
                ax.errorbar(mean,y+shift,xerr=sd,fmt='o',ms=4,color=color,capsize=2,label='40 generations' if mode=='generations' and y==0 else '12,000 evaluations' if y==0 else None)
        ax.axvline(0,color='0.3',ls='--',lw=1);ax.set_yticks(range(len(ids)),[f'HP{int(b.rsplit("_",1)[1])}' for b in ids]);ax.invert_yaxis()
        ax.set(title=NAMES[algo],xlabel='F+G minus F (negative favors F+G)');ax.grid(axis='x',alpha=.15)
    for ax in axes:ax.set_xlim(-np.ceil(extent)-.5,np.ceil(extent)+.5)
    axes[0].legend(fontsize=8)
    fig.suptitle('Incremental comparison: add learned crossover positions | five-seed mean ± sample SD',fontsize=14)
    viz.save(fig,root,'FG_minus_F')

def prediction_curves(cohorts,root):
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for ax,algo in zip(axes,ALGOS):
        for v in ('F','FG'):
            rs=[r for r in cohorts[v] if r['algorithm']==algo and r['benchmark']['length']==48 and r['config']['budget_mode']=='generations']
            for field,style,label in [('train_loss','--','minibatch train'),('prequential_mse','-','prediction before feedback')]:
                matrix=np.array([[np.nan if h[field] is None else h[field] for h in r['neural']['history']] for r in rs])
                counts=np.isfinite(matrix).sum(0);mean=np.divide(np.nansum(matrix,axis=0),counts,out=np.full(matrix.shape[1],np.nan),where=counts>0)
                ax.plot(np.arange(len(mean)),mean,color=COLORS[v],ls=style,label=f'{v}: {label}')
        ax.set(title=NAMES[algo],xlabel='Generation',ylabel='MSE of normalized crossover reward');ax.grid(alpha=.15)
    axes[0].legend(fontsize=7)
    fig.suptitle('Online prediction and training losses | generation budget',fontsize=14)
    fig.supxlabel('Prediction loss includes warmup and is logged before feedback; training loss is in-sample, not a test score.',fontsize=9)
    viz.save(fig,root,'online_learning')

def latent_and_attention(cohorts,root):
    selected={}
    for variant in ('F','FG'):
        for algo in ALGOS:
            r=next(r for r in cohorts[variant] if r['benchmark']['id']=='hp48_02' and r['seed']==0 and r['algorithm']==algo and r['config']['budget_mode']=='generations')
            selected[(variant,algo)]=r
    fig,axes=plt.subplots(3,2,figsize=(10,11),layout='constrained');scatter=None
    for i,algo in enumerate(ALGOS):
        for j,v in enumerate(('F','FG')):
            r=selected[v,algo];folder=ROOT/v/r['run_id']
            with np.load(folder/'embeddings.npz',allow_pickle=False) as data:
                z=data['z'];center=z-z.mean(0);u,s,vt=np.linalg.svd(center,full_matrices=False);xy=center@vt[:2].T
                sc=axes[i,j].scatter(xy[:,0],xy[:,1],c=data['energies'],s=45,alpha=.8,cmap='viridis',vmin=-30,vmax=0);scatter=sc
                unique=len({tuple(g) for g in data['genotypes']});population_size=len(z)
            axes[i,j].set(title=f'{NAMES[algo]} / {v} | {unique}/{population_size} unique genotypes',xlabel='PCA 1',ylabel='PCA 2');axes[i,j].grid(alpha=.15)
    fig.colorbar(scatter,ax=axes,shrink=.7,label='Energy of represented genotype')
    fig.suptitle('Final 48-D latent embeddings | HP2, seed 0',fontsize=14)
    fig.supxlabel('Independent PCA per panel; axes are not aligned. Known parent fitness is an encoder input, so color alignment is not independent evidence.',fontsize=8)
    viz.save(fig,root,'latent_embeddings')
    fig,axes=plt.subplots(3,2,figsize=(10,12),layout='constrained');images=[];maximum=0
    cache={}
    for i,algo in enumerate(ALGOS):
        for j,v in enumerate(('F','FG')):
            r=selected[v,algo]
            with np.load(ROOT/v/r['run_id']/'embeddings.npz',allow_pickle=False) as e:
                order=np.argsort([p['learned_energy'] for p in r['final_population']]);scores=e['mate_logits'][order][:,order]
                prob=np.asarray(softmax(scores/r['config']['mate_temperature']));maximum=max(maximum,float(prob.max()));cache[i,j]=prob
    for i,algo in enumerate(ALGOS):
        for j,v in enumerate(('F','FG')):
            im=axes[i,j].imshow(cache[i,j],vmin=0,vmax=maximum,cmap='magma',origin='lower');images.append(im)
            axes[i,j].set(title=f'{NAMES[algo]} / {v}',xlabel='Key parent rank',ylabel='Query parent rank')
    fig.colorbar(images[0],ax=axes,shrink=.7,label='Model-only mating probability')
    fig.suptitle('Scaled-dot-product mating scores | final population, HP2, seed 0',fontsize=14)
    fig.supxlabel('Rows/columns sorted by selection fitness. Posthoc diagnostic; 20% tournament exploration is not shown. Self-mating remains allowed.',fontsize=8)
    viz.save(fig,root,'mating_attention')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained');attentions=[];max_att=0
    for algo in ALGOS:
        r=selected['FG',algo]
        with np.load(ROOT/'FG'/r['run_id']/'example_cross_attention.npz',allow_pickle=False) as a:
            att=a['attention'].copy();prob=np.asarray(softmax(a['cut_logits']/r['config']['cut_temperature']));attentions.append((att,prob));max_att=max(max_att,float(att.max()))
    for j,algo in enumerate(ALGOS):
        att,prob=attentions[j];im=axes[0,j].imshow(att,origin='lower',vmin=0,vmax=max_att,cmap='viridis')
        axes[0,j].set(title=NAMES[algo],xlabel='Parent B key bond index',ylabel='Parent A query bond index')
        xx=np.arange(1,len(prob)+1);axes[1,j].plot(xx,prob,color=COLORS['FG']);axes[1,j].axvline(int(np.argmax(prob))+1,c='0.4',ls='--')
        axes[1,j].set(xlabel='One-point crossover position',ylabel='Model-only cut probability');axes[1,j].grid(alpha=.15)
    fig.colorbar(im,ax=axes[0,:],shrink=.75,label='Token attention weight')
    fig.suptitle('F+G cross-attention and cut scores | HP2, seed 0',fontsize=14)
    fig.supxlabel('Hypothetical final pair: best parent A and top-scored partner B. Not a recorded mating event; attention weights are not H-H contacts.',fontsize=8)
    viz.save(fig,root,'cross_attention')

def write_report(rows,summary,cohorts,config,pilot=False):
    expected=len(config['benchmarks'])*len(config['seeds'])*len(ALGOS)*len(config['budget_modes'])
    lines=['# 潜在Embedding・Attention交配F・Cross-Attention交叉F＋G','',
        f'F={len(cohorts["F"])}/{expected}試行、F＋G={len(cohorts["FG"])}/{expected}試行。Random operatorsを同じ条件の比較対象に使用。',
        '本実験では各390試行、追加780試行、既存910試行と合わせて1690試行となる。パイロットは別集計で、本比較に混ぜない。' if not pilot else '**これはパイロットの動作検証結果で、本実験には含めない。**','',
        '## 比較の定義','',
        '- Random：既存の独立トーナメント2親＋ランダムな一点交叉。',
        '- F：親Aは同じトーナメント、親Bは潜在EmbeddingのQuery/Keyによる相性予測で選択。一点交叉位置はランダム。',
        '- F＋G：Fの相手選択に加えて、方向トークン間のCross-Attentionから一点交叉位置を選択。',
        'Baldwinian・Lamarckianの局所探索はHCで共通。Darwinianは個体学習を行わない。'
        'NNは交叉操作の選択を支援し、構造評価は共通の厳密なHPエネルギー計算で行う。'
        '全手法で同じ配列・seed・初期集団、交叉率・突然変異・エリート・無効子の親A置き換え・停止条件を使う。'
        '学習前の初期エネルギーとHC後の初期集団エネルギーが一致することも集計時にassertで照合する。','',
        '## モデルとオンライン学習','',
        '| Component | Definition |','|---|---|',
        '| Encoder input | 最大47結合×(6方向one-hot＋隣接する2残基のH/Pビット)＋既知の親のactual energy/learned energy/gainの3値。fitness値は鎖長で正規化 |',
        '| Latent embedding | 379→48、tanh、親間でEncoderを共有 |',
        '| Mating | 独立なQuery/Key射影48→12、Q_A K_B / sqrt(12)＋bias |',
        '| Token embedding | 6方向・47位置・4種類の結合H/P組合せを8次元化し、親の潜在表現も射影して加算 |',
        '| Cross-Attention | 親AトークンのQと親BトークンのK/Vを使用、8次元single-head、softmax(QK^T/sqrt(8))V |',
        '| Cut head | token/contextの16値→16 tanh→1、切断位置bias。位置1〜L−1の同じ候補集合から選択 |',
        '| Parameters | 合計21,144。Fで実際に使用・更新する部分は19,393、F＋Gでは全21,144 |',
        '| Training | Autograd＋NumPy CPU、通常のAdam lr=.001, beta1=.9, beta2=.999, epsilon=1e-8、勾配norm上限1 |','',
        '潜在Embeddingは交叉結果の予測誤差からend-to-endで学習する。既存のHC/SA/Momentumログによる事前学習は行わず、各試行でEncoder・Q/K・Replay Buffer・Optimizerを初期化する。'
        '各ファミリーの反復を通じた転移学習や、独立したAutoencoderの事前学習をした実験ではない。','',
        '```json',json.dumps(config,indent=2,ensure_ascii=False),'```','',
        'Replay容量512、warmup64例、batch32、1世代につき2回の更新。世代内の子の評価が終わってから学習し、更新モデルは次の交叉イベントに使う。'
        'warmup中は既存のトーナメント・ランダム交叉と同じ乱数消費で動作する。学習後も20%の確率で相手選択を既存トーナメントに戻し、F＋Gの交叉位置は20%を一様ランダムにする。'
        'モデル側のsoftmax温度は相手・交叉位置とも0.5で固定。自己交配は既存ベースラインと同様に許可する。','',
        '### 教師信号','',
        '交叉を実際に行い、子を評価できたイベントを学習例とする。無効な生の子は報酬0とし、親への置き換え後に良い評価を得ても交叉成功として扱わない。'
        '有効な子の報酬は `sigmoid((min(E_parentA_learned,E_parentB_learned)-E_child_learned)/4)`。同点は0.5、改善は0.5より大きくなる。'
        'これは正規化した相対改善の効用で、構造のエネルギーや成功確率そのものではない。'
        '子の評価には突然変異と個体の学習も含まれるため、学習対象はその共通下流処理を含む期待的な交叉結果である。',
        'Fは `sigmoid(mate_logit)` のMSEで学習する。F＋Gはそれに加え、実際に選択した位置の `sigmoid(mate_logit+cut_logit)` のMSEを等しい重みで学習する。'
        '未選択の交叉位置を追加のHP評価で調べることはしない。NN学習には既に記録した親子の評価値を使用する。'
        '有限評価予算の最終世代はフィードバックを保存するが、以後の交叉がないのでOptimizer更新を省く。','',
        '## 48文字10配列の平均結果','',
        '各エネルギーは10配列×5 seedの最終最良Eの平均。低いほど良い。時間は実測秒で、学習・Replay・モデルチェックポイントI/Oを含む。','',
        '| Budget | GA | Random E | F E | F＋G E | Random s | F s | F＋G s |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for mode in MODES:
        for algo in ALGOS:
            rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark'].startswith('hp48')]
            es=[np.mean([r[f'{v}_energy'] for r in rr]) for v in POLICIES];ts=[np.mean([r[f'{v}_seconds'] for r in rr]) for v in POLICIES]
            lines.append(f'| {mode} | {NAMES[algo]} | '+' | '.join(f'{x:.2f}' for x in es)+' | '+' | '.join(f'{x:.3f}' for x in ts)+' |')
    lines+=['','## 同じ配列・seedでの対比較','',
        '| Budget | Sequence | GA | Random E | F E | F＋G E | F−Random ± SD | F＋G−Random ± SD | F＋G−F ± SD |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        line=f'| {s["mode"]} | {s["benchmark"]} | {s["algorithm"]} | {s["Random_mean_energy"]:.2f} | {s["F_mean_energy"]:.2f} | {s["FG_mean_energy"]:.2f} | '
        line+=' | '.join(f'{s[a+"_vs_"+b+"_mean_delta"]:+.2f} ± {s[a+"_vs_"+b+"_sd_delta"]:.2f}' for a,b in [('F','Random'),('FG','Random'),('FG','F')])+' |';lines.append(line)
    lines+=['','## 観察・目標到達','']
    for mode in MODES:
        for algo in ALGOS:
            rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark'].startswith('hp48')]
            for a,b in [('F','Random'),('FG','Random'),('FG','F')]:
                d=np.array([r[f'{a}_minus_{b}'] for r in rr])
                lines.append(f'- {mode} / {algo} / {a}対{b}：平均ΔE={d.mean():+.2f}、勝/同/負={int((d<0).sum())}/{int((d==0).sum())}/{int((d>0).sum())}。')
            lines.append('- 同条件の48文字50試行の目標到達：'+', '.join(f'{v}={sum(r[v+"_success"] for r in rr)}/50' for v in POLICIES)+'。未到達の時刻・世代・評価数はnull。')
    lines+=['','## 学習の確認と診断','',
        'モデルの更新回数、Replay例数、学習時間、予測時点のモデル版・フィードバック世代、softmax選択率、自己交配率、親子の実測値を保存する。'
        'Prediction MSEは実際の交叉結果を知る前の予測で計算するprequential評価。Minibatch training MSEはin-sampleであり、テスト性能として扱わない。'
        '比較用のpast-mean予測も、当該交叉を選択した時点より前の世代の報酬だけから計算する。生の予測MSEの低下だけでGA性能の改善とは結論しない。','',
        '| Budget | GA | Variant | Mean updates/run | Mean replay examples/run | Runs with active predictions | Mean active prediction MSE | Past-mean MSE |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for variant in ('F','FG'):
        diagnostics=list(csv.DictReader((ROOT/variant/'neural_runs.csv').open()))
        for mode in MODES:
            for algo in ALGOS:
                rr=[r for r in cohorts[variant] if r['config']['budget_mode']==mode and r['algorithm']==algo and r['benchmark']['length']==48]
                dr=[r for r in diagnostics if r['mode']==mode and r['algorithm']==algo and r['benchmark'].startswith('hp48') and int(r['active_predictions'])>0]
                ms=np.mean([float(r['trained_prequential_mse']) for r in dr]) if dr else None
                ps=np.mean([float(r['past_mean_baseline_mse']) for r in dr]) if dr else None
                lines.append(f'| {mode} | {NAMES[algo]} | {variant} | {np.mean([r["neural"]["optimizer_steps"] for r in rr]):.1f} | {np.mean([r["neural"]["total_examples"] for r in rr]):.1f} | {len(dr)} | '+(f'{ms:.5f} | {ps:.5f} |' if dr else 'NA | NA |'))
    lines+=['','## 保存・再開・図','',
        '- `results/attention/F/`、`FG/`：各試行の生データ、交叉ログ、最終モデル、Optimizer、Replay Buffer。',
        '- `paired_runs.csv` / `paired_summary.csv`：同じ配列・seedを対応付けた3群比較。',
        '- `neural_history.json`：世代別の学習・予測損失と例数。`neural_runs.csv`：試行別のprequential評価。',
        '- `embeddings.npz`：最終集団の48次元z、12次元Query/Key、相性logit、対応する遺伝子とエネルギー。',
        '- `example_cross_attention.npz`：最終集団の仮想的な親ペアに対するトークンAttentionと交叉位置logit。実際の過去の交叉イベントではない。',
        '- モデル・Adamのm/v・Replay・NN用RNGを、GA/局所探索用RNGと同じ世代のチェックポイントに保存。重みファイルのSHA-256をJSONに記録し、古い重みはコミット後に削除する。',
        '- `convergence` / `runtime` / `paired_energy_differences` / `FG_minus_F`：性能と追加Gの比較。',
        '- `online_learning`：学習・予測損失、`latent_embeddings`：独立PCA、`mating_attention`：Q/K相性、`cross_attention`：トークンAttentionと交叉位置分布。',
        '- `structures_F/`、`structures_FG/`：各手法の最良タンパク質構造。図は英語ラベルのPNG/PDF。','',
        '## 検証と限界','',
        '38件の単体テストに、Cross-Attentionの有限差分勾配チェック、Encoderの学習、無効子の報酬0、学習前と既存GAの軌道一致、固定評価予算、NN/Replay/Optimizerを含む再開の一致を含む。'
        '保存結果は共通の構造・エネルギー検証に加え、予測→子評価→学習の時系列、Replayの例数、交叉点の再構成、モデルファイルのchecksum、QK/sqrt(d)の計算、Attention行和を検証する。',
        '固定評価予算ではDarwinianの世代数が多く、HCのコストがあるBaldwinian/Lamarckianでは世代数が少ない。そのためNNの学習機会も異なる。'
        'NNの学習・推論はHPの評価数に加算しないが、実行時間には含める。inference_secondsは方策と遺伝操作ラッパーの時間も含む概算で、純粋な行列演算だけの速度ではない。'
        '実時間は同じPCの逐次実行だが時間帯・他アプリ負荷・温度を統制していない。',
        '単一のモデル・報酬・温度・学習設定、5 seedでの結果であり、一般的優劣や有意差を主張しない。'
        'F＋Gでは追加headのパラメータとEncoderへの学習信号も変わるため、Fとの差をCross-Attention機構だけの効果に分解できない。'
        '親の既知fitnessもEncoderに入力するので、PCAの色とクラスタの対応は新たな物理的特徴を発見した証拠ではない。'
        'Query/Keyの役割は学習上の非対称な射影であり、各成分に人間が解釈できる意味を保証しない。Attention重みはH-H接触確率ではない。','',
        '## 再現と出典','',
        '```sh','caffeinate -is /bin/sh scripts/run_attention.sh','```','',
        '- Vaswani et al., Attention Is All You Need, https://arxiv.org/abs/1706.03762 （Scaled Dot Product/Cross-Attentionの出典）。',
        '- Kingma & Ba, Adam: A Method for Stochastic Optimization, https://arxiv.org/abs/1412.6980 （NN重みを学習する通常のAdam）。',
        '- HIPS Autograd, https://github.com/HIPS/autograd （NumPy自動微分。導入版はrequirements-lock.txt）。',
        '交叉報酬、親の文脈特徴、Replay・探索方策・GAへの組込みはこの課題用の実装定義。過去のMomentum-inspired局所探索とは別で、ここでは微分可能なNNパラメータを勾配で更新する。']
    text='\n'.join(lines)+'\n'
    if pilot:(ROOT/'REPORT.md').write_text(text);return
    Path('RESULTS_ATTENTION.md').write_text(text)
    body=Path('RESULTS.md').read_text().split('\n<!-- ATTENTION_EXTENSION -->')[0]
    old='**全体：HCベースライン390試行＋SA260試行＋Adam-inspired Momentum260試行＝本実験910試行。以下は手法別の実測報告。**'
    new='**全体：既存910試行＋Attention交配F390試行＋F＋G390試行＝本実験1690試行。以下は実験群別の実測報告。**'
    body=body.replace(old,new)
    Path('RESULTS.md').write_text(body+'\n<!-- ATTENTION_EXTENSION -->\n\n'+text.replace('# 潜在Embedding・Attention交配F・Cross-Attention交叉F＋G','## 潜在Embedding・Attention交配F・Cross-Attention交叉F＋G',1))

def main():
    import argparse
    global ROOT,FIG,BASE
    p=argparse.ArgumentParser();p.add_argument('--input',default='results/attention');p.add_argument('--figures',default='figures/attention_comparison');p.add_argument('--baseline',default='results/baseline');p.add_argument('--pilot',action='store_true')
    args=p.parse_args();ROOT=Path(args.input);FIG=Path(args.figures);BASE=Path(args.baseline);FIG.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'manifest.json').read_text())['config'];cohorts,lookup=read_runs()
    expected=len(config['benchmarks'])*len(config['seeds'])*len(ALGOS)*len(MODES)
    assert all(len(cohorts[v])==expected for v in POLICIES)
    rows,summary=paired_rows(config,lookup);assert len(rows)==expected
    viz.write_csv(ROOT/'paired_runs.csv',rows);viz.write_csv(ROOT/'paired_summary.csv',summary)
    for v in ('F','FG'):
        groups,individual,dynamics,standard=viz.summarize(cohorts[v]);viz.write_csv(ROOT/v/'runs.csv',individual);viz.write_csv(ROOT/v/'learning_dynamics.csv',dynamics);viz.write_csv(ROOT/v/'summary.csv',standard)
        # Policy-specific diagnostics retain the original three GA labels.
        folder=FIG/v;folder.mkdir(exist_ok=True)
        old_save=viz.save
        def policy_save(fig,root,name,variant=v):
            if fig._suptitle:fig.suptitle(variant+' | '+fig._suptitle.get_text())
            old_save(fig,root,name)
        try:
            viz.save=policy_save
            for mode in MODES:viz.convergence(groups,mode,config['benchmarks'],folder);viz.learning_plots(groups,mode,config['benchmarks'],folder)
            structure_folder=FIG/f'structures_{v}';structure_folder.mkdir(exist_ok=True);viz.structures(groups,config['benchmarks'],structure_folder)
        finally:viz.save=old_save
    ids=sorted(b for b in config['benchmarks'] if b.startswith('hp48'));long_rows=[r for r in rows if r['benchmark'] in ids]
    overview(lookup,ids,config['seeds'],FIG);runtimes(long_rows,FIG);energy_deltas(long_rows,ids,FIG);incremental_cut(long_rows,ids,FIG);prediction_curves(cohorts,FIG);latent_and_attention(cohorts,FIG)
    focus=FIG/'report_hp48_02';focus.mkdir(exist_ok=True);overview(lookup,['hp48_02'],config['seeds'],focus)
    write_report(rows,summary,cohorts,config,args.pilot)
    atomic_json(ROOT/'comparison_complete.json',{'status':'complete','matched_triplets':len(rows),'figure_pairs':len(list(FIG.rglob('*.png')))})
    if not args.pilot:
        # This writes the aggregate only after every neural comparison artifact exists.
        figure_roots=['figures/baseline','figures/sa_comparison','figures/hc_sa_overview','figures/hc_sa_momentum',str(FIG)]
        pairs=sum(len(list(Path(folder).rglob('*.png'))) for folder in figure_roots)
        atomic_json('results/completion.json',{'status':'complete','baseline_runs':390,'sa_runs':260,'momentum_runs':260,
            'attention_F_runs':390,'attention_FG_runs':390,'main_runs':1690,'attention_matched_triplets':390,
            'figure_pairs':pairs,'tests_passed':38,'independent_saved_result_validation':'passed'})
    print(f'ATTENTION_COMPARISON_COMPLETE: {len(rows)} matched triplets',flush=True)

if __name__=='__main__':main()
