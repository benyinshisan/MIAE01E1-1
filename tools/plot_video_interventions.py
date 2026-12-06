"""Plot archived 21:2 fork actions against video time. 陈博文 2260031814."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('docs/evidence/issue-56')
    record=json.loads((root/'causal-study-v1/video-diagnostic.json').read_text())
    names=['base','hold','up','down','alternating_up','alternating_down','blocked_up','blocked_down']
    assert set(names)==set(record['branches'])
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
    for i,name in enumerate(names):
        trace=record['branches'][name]['trace'][:12]
        seconds=[45/60+(v['frame']-48)/120 for v in trace]
        for ax,key in zip(axes,['left_action','right_action']):
            ax.step(seconds,[v[key]+i*7 for v in trace],where='post',lw=1.6,label=name)
    for ax in axes:
        ax.set_yticks([i*7+2.5 for i in range(8)],names)
        ax.axvspan(45/60+(476-48)/120,45/60+(508-48)/120,color='#dde7ef',alpha=.5)
        ax.grid(axis='x',alpha=.2)
    axes[0].set_title('Left requested actions (0–5 within each row); shaded: eight-decision intervention')
    axes[1].set_title('Frozen right DQN actions (0–5 within each row)')
    axes[1].set_xlabel('Equivalent time in the archived 2× video (seconds)')
    fig.suptitle('formal-70304: same fork at emulator frame 476; all eight branches win the next point')
    fig.savefig(root/'video-intervention-actions.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
