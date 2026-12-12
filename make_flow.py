import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(12, 4.3)); ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(0, 4.3)
def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.08', fc=fc, ec='#2B5C7A', lw=1.2))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=9)
def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12, color='#2B5C7A', lw=1.2))
row1 = [('1 Hz sensor stream\n(one experiment)', '#D6E4F0'), ('Rolling mean and std\nof 6 sensors', '#D6E4F0'), ('Seconds 0-200\nfit scaler and\n4 detectors + ensemble', '#E3F1E8'), ('Seconds 200-300\nset threshold\n(model-specific percentile)', '#FFF3D6')]
for i, (t, c) in enumerate(row1):
    x = 0.2 + i * 3.0; box(x, 3.0, 2.6, 1.0, t, c)
    if i < 3: arr(x + 2.6, 3.5, x + 3.0, 3.5)
arr(10.5, 3.0, 10.5, 2.55); ax.plot([10.5, 1.5], [2.55, 2.55], color='#2B5C7A', lw=1.2); arr(1.5, 2.55, 1.5, 2.2)
row2 = [('Seconds 300+\nscore every second', '#E3F1E8'), ('Alarm if score above\nthreshold for k s in a row', '#FADBD3'), ('Operator alert', '#FADBD3'), ('Evaluation against labels:\nper-second, per-event,\nfalse alarms per hour', '#D6E4F0')]
for i, (t, c) in enumerate(row2):
    x = 0.2 + i * 3.0; box(x, 1.0, 2.6, 1.2, t, c)
    if i < 3: arr(x + 2.6, 1.6, x + 3.0, 1.6)
ax.text(6, 0.35, 'Labels are not used to fit the detectors or to set their thresholds. They are only used to score the alarms.', ha='center', fontsize=9, style='italic')
plt.savefig('figures/fig0_flow.png', dpi=150, bbox_inches='tight')
