import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(9, 16))
ax.set_xlim(0, 9)
ax.set_ylim(0, 16)
ax.axis('off')
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#0f1117')

# ── helpers ──────────────────────────────────────────────────────────────────
def draw_node(ax, x, y, w, h, label, color, text_color='white', radius=0.3):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle=f"round,pad=0.05,rounding_size={radius}",
                         linewidth=1.5, edgecolor=color,
                         facecolor=color + '33')   # semi-transparent fill
    ax.add_patch(box)
    ax.text(x, y, label, ha='center', va='center',
            fontsize=9.5, color=text_color, fontweight='bold',
            multialignment='center')

def arrow(ax, x1, y1, x2, y2, color='#aaaaaa', label='', label_side='right'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=1.8, connectionstyle='arc3,rad=0'))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        offset = 0.25 if label_side == 'right' else -0.25
        ax.text(mx + offset, my, label, fontsize=8, color=color,
                ha='left' if label_side == 'right' else 'right', va='center')

# ── node positions (center x, center y) ──────────────────────────────────────
NW, NH = 3.8, 0.7   # node width / height

positions = {
    'START':            (4.5, 15.0),
    'input_reflector':  (4.5, 13.2),
    'retriever':        (4.5, 11.2),
    'plan_generator':   (4.5,  9.2),
    'output_reflector': (4.5,  7.2),
    'router':           (4.5,  5.2),
    'END':              (4.5,  3.2),
}

colors = {
    'START':            '#22c55e',
    'input_reflector':  '#3b82f6',
    'retriever':        '#f59e0b',
    'plan_generator':   '#8b5cf6',
    'output_reflector': '#3b82f6',
    'router':           '#ef4444',
    'END':              '#22c55e',
}

labels = {
    'START':            'START',
    'input_reflector':  'Input Reflector\n(Enhance & Clarify User Query)',
    'retriever':        'RAG Retriever\n(Fetch Gym Knowledge)',
    'plan_generator':   'Plan Generator\n(Diet Plan / Exercise Split)',
    'output_reflector': 'Output Reflector\n(Score & Critique the Plan)',
    'router':           'Router\n(Good enough?)',
    'END':              'END',
}

# ── draw nodes ────────────────────────────────────────────────────────────────
for key, (x, y) in positions.items():
    w = 1.2 if key in ('START', 'END') else NW
    draw_node(ax, x, y, w, NH, labels[key], colors[key])

# ── main flow arrows ──────────────────────────────────────────────────────────
main_flow = [
    ('START', 'input_reflector'),
    ('input_reflector', 'retriever'),
    ('retriever', 'plan_generator'),
    ('plan_generator', 'output_reflector'),
    ('output_reflector', 'router'),
]
for a, b in main_flow:
    x1, y1 = positions[a];  y1 -= NH/2
    x2, y2 = positions[b];  y2 += NH/2
    arrow(ax, x1, y1, x2, y2, color='#aaaaaa')

# ── router → END (yes / good enough) ─────────────────────────────────────────
rx, ry = positions['router'];   ry -= NH/2
ex, ey = positions['END'];      ey += NH/2
arrow(ax, rx, ry, ex, ey, color='#22c55e', label='Yes ✓', label_side='right')

# ── router → plan_generator feedback loop (left side) ────────────────────────
# go left from router, up, then right into plan_generator
rx, ry = positions['router']
px, py = positions['plan_generator']

loop_x = 1.2   # left column x

# router left edge → loop column
ax.annotate('', xy=(loop_x, ry), xytext=(rx - NW/2, ry),
            arrowprops=dict(arrowstyle='-', color='#ef4444', lw=1.8))
# loop column down → up
ax.annotate('', xy=(loop_x, py), xytext=(loop_x, ry),
            arrowprops=dict(arrowstyle='-', color='#ef4444', lw=1.8))
# loop column → plan_generator left edge
ax.annotate('', xy=(px - NW/2, py), xytext=(loop_x, py),
            arrowprops=dict(arrowstyle='->', color='#ef4444', lw=1.8))

ax.text(loop_x - 0.15, (ry + py) / 2,
        'No — refine\nwith feedback', fontsize=8, color='#ef4444',
        ha='right', va='center', multialignment='center')

# ── legend ────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(color='#3b82f6', label='Reflection Agent'),
    mpatches.Patch(color='#f59e0b', label='RAG Node'),
    mpatches.Patch(color='#8b5cf6', label='Generator Node'),
    mpatches.Patch(color='#ef4444', label='Decision / Loop'),
    mpatches.Patch(color='#22c55e', label='Start / End'),
]
ax.legend(handles=legend_items, loc='lower right',
          facecolor='#1e2130', edgecolor='#444', labelcolor='white',
          fontsize=8.5, framealpha=0.9)

plt.title('Reflection + RAG Chatbot — LangGraph Architecture',
          color='white', fontsize=12, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig(r'c:\Users\Buran\langraph\RAG\graph_architecture.png',
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print("Saved: graph_architecture.png")
