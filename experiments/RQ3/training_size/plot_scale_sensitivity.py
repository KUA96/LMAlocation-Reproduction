"""Create publication plots only from complete experimental records."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--input',type=Path,default=HERE/'table27_summary.csv')
parser.add_argument('--font',type=Path,help='Optional Chinese font file for axis labels')
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
with args.input.open(encoding='utf-8-sig',newline='') as f:
    rows={(r['model'],int(r['train_size']),r['metric']):r for r in csv.DictReader(f)}
plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'path','figure.dpi':160})
if args.font:
    font_manager.fontManager.addfont(args.font)
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=args.font).get_name()
sizes=(135,270,405,540)
for key,label in [('hit_f1','Hit-F1'),('exact_span_f1','Exact Span F1')]:
    fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained')
    for model,name,marker,color in [('bert_crf','BERT-CRF','o','#1f77b4'),
            ('roberta_crf','RoBERTa-CRF','s','#ff7f0e'),('spanbert','SpanBERT','^','#2ca02c')]:
        results=[rows[model,n,key] for n in sizes]
        assert all(int(r['seed_count'])==3 for r in results)
        ax.errorbar(sizes,[float(r['mean']) for r in results],yerr=[float(r['sample_sd']) for r in results],
                    label=name,marker=marker,color=color,capsize=4,linewidth=1.6)
    ax.set_xticks(sizes)
    ax.set_xlabel('训练样本数' if args.font else 'Number of Training Samples')
    ax.set_ylabel(label + ' (%)')
    if key == 'hit_f1':
        ax.set_ylim(.5, 1)
        ax.set_yticks([.5,.6,.7,.8,.9,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
    ax.grid(axis='y',color='#d9d9d9',linewidth=.65)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower right')
    for ext in ('png','svg'):
        fig.savefig(args.output/f'scale_{key}.{ext}',dpi=300)
    plt.close(fig)
