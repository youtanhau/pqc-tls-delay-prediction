"""Regenerate publication figures from the study predictions and metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'results'
FIG = RESULTS/'figures'
FIG.mkdir(exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
for font in ['Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK JP']:
    if font in fonts:
        plt.rcParams['font.sans-serif']=[font,'DejaVu Sans']
        break
plt.rcParams.update({'font.size': 10, 'axes.unicode_minus': False, 'figure.dpi':150,
                     'axes.spines.top':False, 'axes.spines.right':False})
COLORS=['#486885','#9c6d35','#2c836f','#8c6b9f','#a74543']
LABELS={'linear':'线性回归','quadratic_ridge':'二次岭回归','random_forest':'随机森林','mlp':'MLP','quadratic_no_tls':'二次岭回归（无 TLS 类型）'}

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG/name, dpi=240, bbox_inches='tight', facecolor='white')
    plt.close(fig)

observed=pd.read_csv(RESULTS/'observed_delay.csv')
fig,ax=plt.subplots(figsize=(6.5,3.4))
for col,label,c in zip(['p50_ms','p95_ms','p99_ms'],['p50','p95','p99'],COLORS):
    ax.plot(observed.loss_pct,observed[col],marker='o',label=label,color=c,linewidth=1.9)
ax.set(xlabel='丢包率（%）',ylabel='TTFB 中位数（ms）',xticks=observed.loss_pct)
ax.grid(axis='y',alpha=.22);ax.legend(frameon=False, ncol=3,loc='upper left')
save(fig,'observed_latency.png')

metrics=pd.read_csv(RESULTS/'metrics.csv')
fig,ax=plt.subplots(figsize=(6.7,3.6))
protocols=['grouped','holdout_loss','holdout_rtt']; models=['linear','quadratic_ridge','random_forest','mlp']
for i,m in enumerate(models):
    rs=metrics[metrics.model.eq(m)].groupby('protocol').mae_ms.agg(['mean','std']).reindex(protocols)
    ax.bar(np.arange(3)+(i-1.5)*.19,rs['mean'],width=.17,label=LABELS[m],color=COLORS[i],yerr=rs['std'].fillna(0),capsize=2)
ax.set_xticks(np.arange(3),['网络组合留出','丢包率留出','RTT 留出']);ax.set_ylabel('MAE（ms）');ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,loc='upper left',ncol=2)
save(fig,'protocol_comparison.png')

loss=pd.read_csv(RESULTS/'by_loss.csv')
fig,ax=plt.subplots(figsize=(6.5,3.5))
for m,c in zip(models,COLORS):
    sub=loss[(loss.protocol=='holdout_loss')&(loss.model==m)].sort_values('loss_pct')
    ax.plot(sub.loss_pct,sub['mean'],marker='o',label=LABELS[m],color=c,linewidth=1.75)
ax.set(xlabel='被留出的丢包率（%）',ylabel='MAE（ms）',xticks=observed.loss_pct)
ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,ncol=2,loc='upper left')
save(fig,'loss_holdout_error.png')

pred=pd.read_csv(RESULTS/'predictions.csv')
fig,axes=plt.subplots(1,2,figsize=(6.65,3.3),sharex=True,sharey=True)
sub=pred[(pred.protocol=='grouped')&(pred.seed==42)]
for ax,m,c in zip(axes,['random_forest','mlp'],[COLORS[2],COLORS[3]]):
    s=sub[sub.model==m]
    ax.scatter(s.p95_ms,s.prediction_ms,s=8,alpha=.35,color=c,edgecolors='none');ax.plot([0,1400],[0,1400],ls='--',color='#666',lw=1)
    ax.set_title(LABELS[m]);ax.set_xlabel('实测 p95（ms）');ax.grid(alpha=.12)
axes[0].set_ylabel('预测 p95（ms）')
save(fig,'prediction_scatter.png')
