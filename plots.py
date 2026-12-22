from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

root = Path(__file__).parent
out = root / 'figs'
out.mkdir(exist_ok=True)
samples = pd.read_csv(root / 'data/samples.csv')
iris = pd.read_csv(root / 'data/iris.csv')
boot = pd.read_csv(root / 'data/bootstrap.csv')
species = dict(list(iris.groupby('species')))
colors = ['#2974ad', '#dc7821', '#228759']
length = 'Длина лепестка, см'
width = 'Ширина лепестка, см'
count = 'Число наблюдений'
plt.rcParams.update({'figure.figsize': (7.5, 3.6), 'font.size': 10, 'axes.axisbelow': True})


def save(name):
    plt.tight_layout()
    plt.savefig(out / (name + '.png'), dpi=200)
    plt.close()


def histograms(data, edges, titles, name):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    for ax, x, bins, title in zip(axes, data, edges, titles):
        ax.hist(x, bins=bins, color=colors[0], edgecolor='white', linewidth=0.6)
        ax.axvline(x.mean(), color='#b92c30', lw=2.2, label='Среднее')
        ax.axvline(x.median(), color='black', ls='--', label='Медиана')
        ax.set(title=title, xlabel='Значение')
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylabel(count)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.24)
    axes[0].legend(fontsize=9, loc='upper center', ncol=2)
    save(name)


bins = np.linspace(samples.min().min(), samples.max().max(), 21)
histograms([samples[k] for k in samples], [bins] * 3,
           ['Выборка ' + k for k in samples], 'samples')
c = samples.C
sizes = [5, 15, 40]
histograms([c] * 3, [np.linspace(c.min(), c.max(), n + 1) for n in sizes],
           [f'C, {n} интервалов' for n in sizes], 'bins')

names = list(species)
numbers = [len(g) for g in species.values()]
labels = [f'{n} ({n / len(iris):.1%})' for n in numbers]
title = 'Число растений каждого вида'
fig, ax = plt.subplots(figsize=(6, 3))
bars = ax.bar(names, numbers, width=0.55, color=colors)
ax.bar_label(bars, labels, padding=3)
ax.set(title=title, xlabel='Вид', ylabel='Число растений', ylim=(0, 60))
save('counts')
bar = go.Figure(go.Bar(x=names, y=numbers, marker_color=colors, text=labels, textposition='outside'))
bar.update_layout(title=title, xaxis_title='Вид', yaxis_title='Число растений', yaxis_range=[0, 60])

petals = {k: g.petal_length for k, g in species.items()}
fig, ax = plt.subplots(figsize=(6, 3.5))
boxes = ax.boxplot(list(petals.values()), tick_labels=names, patch_artist=True,
                   medianprops={'color': 'black', 'linewidth': 1.6}, whis=1.5)
for box, color in zip(boxes['boxes'], colors):
    box.set_facecolor(color)
    box.set_alpha(0.65)
ax.set(title='Длина лепестка у трёх видов ирисов', xlabel='Вид', ylabel=length)
ax.grid(axis='y', alpha=0.3)
save('box')

title = 'Связь длины и ширины лепестка'
scatter = go.Figure()
fig, ax = plt.subplots()
for (name, g), color in zip(species.items(), colors):
    ax.scatter(g.petal_length, g.petal_width, color=color, alpha=0.7, label=name)
    scatter.add_scatter(x=g.petal_length, y=g.petal_width, name=name,
                        mode='markers', marker_color=color)
ax.set(title=title, xlabel=length, ylabel=width)
ax.legend()
ax.grid(alpha=0.25)
save('scatter')
scatter.update_layout(title=title, xaxis_title=length, yaxis_title=width)

corr = iris.drop(columns='species').corr()
title = 'Корреляции Пирсона между измерениями Iris'
heat = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                            zmin=-1, zmax=1, colorscale='RdBu', texttemplate='%{z:.2f}'))
heat.update_layout(title=title, yaxis_autorange='reversed', xaxis_title='Признак',
                   yaxis_title='Признак', height=540)
fig, ax = plt.subplots(figsize=(7, 3.65))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu', aspect='auto')
ax.set(xticks=range(4), yticks=range(4), xticklabels=corr.columns,
       yticklabels=corr.index, title=title, xlabel='Признак', ylabel='Признак')
for (i, j), r in np.ndenumerate(corr.values):
    ax.text(j, i, f'{r:.2f}', ha='center', va='center', color='white' if abs(r) > .6 else 'black')
fig.colorbar(im, ax=ax, label='r')
save('corr')

with (out / 'iris.html').open('w', encoding='utf-8') as f:
    f.write('<!doctype html><meta charset="utf-8"><title>Iris</title><main style="max-width:950px;margin:auto">')
    for i, plot in enumerate([bar, scatter, heat]):
        f.write(plot.to_html(full_html=False, include_plotlyjs=(i == 0), div_id=f'iris{i}'))
    f.write('</main>')


def ecdf(data, title, xlabel, filename):
    fig, ax = plt.subplots(figsize=(8, 3.7))
    left = min(x.min() for x in data.values()) - 0.2
    right = max(x.max() for x in data.values()) + 0.2
    ax.axhline(0.5, ls='--', color='gray', lw=1)
    if filename == 'iris':
        ax.axvline(4, ls=':', color='black')
    for (name, x), color, marker in zip(data.items(), colors, ['o', 's', 'D']):
        values, freq = np.unique(x, return_counts=True)
        ax.step(np.r_[left, values, right], np.r_[0, freq.cumsum() / len(x), 1],
                where='post', label=f'{name} (Me = {x.median():.3f})', color=color)
        ax.plot(x.median(), 0.5, marker=marker, color=color, fillstyle='none', ms=8)
    ax.set(title=title, xlabel=xlabel, ylabel='Накопленная доля', ylim=(-.025, 1.025),
           yticks=np.arange(0, 1.01, .1), xlim=(left, right))
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=9)
    ax.grid(alpha=0.25)
    save(filename)


ecdf(dict(samples.items()), 'Эмпирические функции распределения A, B и C', 'Значение', 'ecdf')
ecdf(petals, 'Распределение длины лепестка по видам', length, 'iris')

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True, sharey=True)
edges = np.arange(3.975, 4.63, .05)
v = petals['versicolor']
for ax, col, label, value in zip(axes, boot, ['Среднее', 'Медиана'], [v.mean(), v.median()]):
    ax.set_ylim(0, 360)
    ax.hist(boot[col], bins=edges, color=colors[0], edgecolor='white')
    ax.axvline(value, color='firebrick', label=f'Исходное значение {value:.2f}')
    ax.set(title=f'{label} длины лепестка versicolor', xlabel=label + ', см')
    ax.legend(fontsize=8, loc='upper right')
axes[0].set_ylabel('Число повторов')
save('bootstrap')
