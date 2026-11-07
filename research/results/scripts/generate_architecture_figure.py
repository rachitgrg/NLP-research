# generate_architecture_figure.py
# fig_14: architecture of the offline multilingual system (state of 2026-10-27).
# Replaced fig_01 (Stage 1 only) in the paper; fig_01 was removed in D-23 (tag v1-offline-laptop).
# Drawn from the code and decisions D-02, D-06, D-07, D-13 to D-17, D-20; no data input.
# Usage (project root): .\.venv\Scripts\python research\results\scripts\generate_architecture_figure.py [--out <folder>]
import os
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Project root: this file is research/results/scripts/<name>.py
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
research_dir = os.path.join(base_dir, 'research')
_parser = argparse.ArgumentParser()
_parser.add_argument('--out', help='write into this folder instead of research/ (verification runs)')
_args = _parser.parse_args()
figures_dir = os.path.join(_args.out or research_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

plt.rcParams.update({'font.size': 10, 'font.family': 'sans-serif'})

SPEECH = '#DCEAF7'
VISION = '#E3F1E1'
GUIDE = '#FBEBD6'
EDGE = '#34495E'

fig, ax = plt.subplots(figsize=(14, 8.0))
ax.axis('off')
ax.set_xlim(0, 14)
ax.set_ylim(0, 8.0)


def block(x, y, w, h, title, detail, color):
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12',
                                        linewidth=1.6, edgecolor=EDGE, facecolor=color))
    ax.text(x + w / 2, y + h - 0.28, title, ha='center', va='center', fontsize=10.5, fontweight='bold')
    ax.text(x + w / 2, y + (h - 0.45) / 2, detail, ha='center', va='center', fontsize=8.6, linespacing=1.35)
    return (x, y, w, h)


def arrow(start, end, label='', dy=0.18, style='-|>'):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color='#2C3E50', lw=1.6, shrinkA=0, shrinkB=0))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + dy, label,
                ha='center', va='bottom', fontsize=8.3, color='#B03A2E', style='italic')


# Offline boundary: everything inside runs on the laptop with the network off (D-16, C19)
ax.add_patch(patches.FancyBboxPatch((0.15, 0.3), 13.75, 6.35, boxstyle='round,pad=0.02,rounding_size=0.2',
                                    linewidth=1.4, edgecolor='#7F8C8D', facecolor='none', linestyle='--'))
ax.text(0.35, 6.45, 'Laptop, no network  (OFFLINE_MODE; all models on disk, pre-flight check)',
        fontsize=9.5, color='#566573', fontweight='bold', va='center')

# Row 1: speech
mic = block(0.4, 4.35, 1.7, 1.55, 'Microphone', 'spoken request\nHindi or English', SPEECH)
asr = block(2.6, 4.35, 2.7, 1.55, 'Speech recognition', 'faster-whisper large-v3\non-device, translate → English\nlanguage given (D-15)', SPEECH)
nlp = block(5.8, 4.35, 2.6, 1.55, 'Request parser', 'spaCy rules (D-02)\nintent + object\naliases → target name', SPEECH)
fac = block(8.9, 4.35, 2.8, 1.55, 'Detector choice', 'target in the 15 classes?\nyes → closed set\nno → open vocabulary (D-13)', VISION)

# Row 2: vision and guidance
cam = block(0.4, 1.95, 1.7, 1.55, 'Camera', 'webcam frames\n640 px', VISION)
det = block(2.6, 1.95, 2.7, 1.55, 'Detection', 'YOLOv8n, 15 classes\n—or—\nYOLOE-26s text prompt (D-14)', VISION)
flt = block(5.8, 1.95, 2.6, 1.55, 'Target filter', 'threshold 0.25\n2-of-5 frame confirmation\n(D-06)', VISION)
gui = block(8.9, 1.95, 2.8, 1.55, 'Guidance', '5 image-space zones\narrival by box area,\nper object (D-07, D-20)', GUIDE)

# Output
tts = block(8.9, 0.45, 2.8, 1.15, 'Spoken reply', 'phrase table + local voice\nin the user\'s language (D-17)', GUIDE)
spk = block(12.2, 0.45, 1.5, 1.15, 'Speaker', 'audio out', GUIDE)

# Cloud baseline, outside the boundary: evaluation only
ax.add_patch(patches.FancyBboxPatch((9.6, 6.85), 2.6, 0.9, boxstyle='round,pad=0.02,rounding_size=0.12',
                                    linewidth=1.3, edgecolor='#95A5A6', facecolor='white', linestyle=':'))
ax.text(10.9, 7.45, 'Sarvam (cloud)', ha='center', va='center', fontsize=9.5, color='#7F8C8D', fontweight='bold')
ax.text(10.9, 7.1, 'EXP-08 accuracy baseline only', ha='center', va='center', fontsize=8, color='#7F8C8D')

# Speech row arrows
arrow((2.1, 5.12), (2.6, 5.12), 'audio')
arrow((5.3, 5.12), (5.8, 5.12), 'text')
arrow((8.4, 5.12), (8.9, 5.12), 'target')
# Detector choice → detection (down and back along the gap between the rows)
arrow((10.3, 4.35), (10.3, 3.95), style='-')
ax.plot([3.95, 10.3], [3.95, 3.95], color='#2C3E50', lw=1.6)
arrow((3.95, 3.95), (3.95, 3.5))
ax.text(7.1, 4.0, 'detector + text prompt', ha='center', va='bottom', fontsize=8.3, color='#B03A2E', style='italic')
# Vision row arrows
arrow((2.1, 2.72), (2.6, 2.72), 'frames')
arrow((5.3, 2.72), (5.8, 2.72), 'boxes')
arrow((8.4, 2.72), (8.9, 2.72), 'target box')
arrow((10.3, 1.95), (10.3, 1.6))
arrow((11.7, 1.02), (12.2, 1.02))
# Language of the request selects the reply language
ax.plot([3.95, 3.95], [4.35, 4.15], color='#B03A2E', lw=1.1, linestyle='--')
ax.annotate('', xy=(8.9, 1.25), xytext=(0.25, 1.25), arrowprops=dict(arrowstyle='-|>', color='#B03A2E', lw=1.1, linestyle='--'))
ax.plot([0.25, 0.25], [1.25, 4.15], color='#B03A2E', lw=1.1, linestyle='--')
ax.plot([0.25, 3.95], [4.15, 4.15], color='#B03A2E', lw=1.1, linestyle='--')
ax.text(4.6, 1.3, 'request language → reply language', ha='center', va='bottom', fontsize=8.3, color='#B03A2E', style='italic')
# Baseline link (dotted)
ax.plot([3.95, 3.95], [5.9, 7.3], color='#95A5A6', lw=1.1, linestyle=':')
ax.annotate('', xy=(9.6, 7.3), xytext=(3.95, 7.3),
            arrowprops=dict(arrowstyle='-|>', color='#95A5A6', lw=1.1, linestyle=':'))
ax.text(6.8, 7.35, 'same recordings, compared offline vs cloud', ha='center', va='bottom',
        fontsize=8, color='#7F8C8D', style='italic')

ax.set_title('Offline multilingual object finder: system architecture', fontsize=14, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig_14_system_architecture.png'), dpi=300)
plt.close()
print('fig_14 generated successfully.')
