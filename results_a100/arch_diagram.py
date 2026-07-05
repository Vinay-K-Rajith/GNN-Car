"""Research-grade architecture diagram for the Clifford-aware social GNN.
Clean block schematic with tensor shapes, no clutter. -> fig_architecture.png"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 26); ax.set_ylim(0, 12); ax.axis('off')

C = dict(inp='#e0f2fe', enc='#dcfce7', edge='#fef9c3', gnn='#ffedd5',
         dec='#f3e8ff', out='#fee2e2')

def box(x, y, w, h, title, body, fc, tsize=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12',
                 ec='#334155', fc=fc, lw=1.4, zorder=2))
    ax.text(x + w / 2, y + h - 0.42, title, ha='center', va='center',
            fontsize=tsize, weight='bold', zorder=3)
    ax.text(x + w / 2, y + (h - 0.7) / 2, body, ha='center', va='center',
            fontsize=8, zorder=3)
    return (x + w, y + h / 2), (x, y + h / 2)

def arrow(a, b, txt='', dy=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=13,
                 lw=1.3, color='#475569', zorder=1,
                 connectionstyle='arc3,rad=0'))
    if txt:
        ax.text((a[0]+b[0])/2, (a[1]+b[1])/2 + 0.28 + dy, txt, ha='center',
                fontsize=7.5, color='#334155')

ax.text(13, 11.5, 'Clifford-Aware Social GNN — NGSIM US-101 Trajectory Prediction',
        ha='center', fontsize=13, weight='bold')

# inputs
ni_o, _ = box(0.4, 7.6, 3.4, 1.9, 'Node history',
              'per vehicle\n30×[x,y,vx,vy,ax,ay]\n(z-scored)', C['inp'])
ei_o, _ = box(0.4, 2.4, 3.4, 1.9, 'Edge features',
              '6-D per edge\n[Δx,Δy,Δvx,Δvy,\ndist,same-lane]', C['inp'])

# encoder
en_o, en_i = box(4.8, 7.4, 4.2, 2.3, 'Temporal encoder',
                 '2-layer LSTM (6→128)\n+ temporal attention\npool over 30 steps',
                 C['enc'])
# edge lift
el_o, el_i = box(4.8, 2.2, 4.2, 2.3, 'Clifford edge lift',
                 'lift → {scalar,e1,e2,\nbivector}, grade mix\n→ 128-D', C['edge'])
# gnn
gn_o, gn_i = box(10.2, 4.7, 4.6, 3.0, 'Social GNN',
                 '3× GATv2Conv(128,\n4 heads)+edge attn\n+ residual + LayerNorm',
                 C['gnn'])
# decoder
de_o, de_i = box(16.2, 4.7, 4.6, 3.0, 'Multi-modal decoder',
                 'MLP trunk →\nK=6 × (50×2) trajs\n+ K mode logits', C['dec'])
# output
ou_o, ou_i = box(22.0, 5.0, 3.6, 2.4, 'Output',
                 'K=6 hypotheses\n50×[Δx,Δy] (5 s)\n+ probabilities', C['out'])

arrow(ni_o, en_i, 'N×180')
arrow(ei_o, el_i, 'E×6')
arrow(en_o, (gn_i[0], gn_i[1] + 0.6), 'node emb N×128')
arrow(el_o, (gn_i[0], gn_i[1] - 0.6), 'edge emb E×128')
arrow(gn_o, de_i, 'social N×128')
arrow(de_o, ou_i)

# training note strip
ax.text(13, 0.9,
        'Loss: Winner-Takes-All horizon-weighted minADE (best of K) + mode cross-entropy   |   '
        'Graph: ≤8 nearest neighbours within 50 m   |   AdamW, lr 1e-3, ReduceLROnPlateau',
        ha='center', fontsize=7.6, color='#334155',
        bbox=dict(boxstyle='round,pad=0.4', fc='#f1f5f9', ec='#cbd5e1'))

plt.tight_layout()
plt.savefig('fig_architecture.png', dpi=160, bbox_inches='tight')
print('saved fig_architecture.png')
