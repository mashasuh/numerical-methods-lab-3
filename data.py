from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

folder = Path(__file__).parent / 'data'
folder.mkdir(exist_ok=True)
rng = np.random.default_rng(67)

a = rng.normal(0, 1, 1000)
b = rng.uniform(-3, 3, 1000)
c = np.r_[rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)]
rng.shuffle(c)
samples = pd.DataFrame({'A': a, 'B': b, 'C': c})
samples.to_csv(folder / 'samples.csv', index=False)

iris = load_iris(as_frame=True)
flowers = iris.data.copy()
flowers.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
flowers['species'] = iris.target_names[iris.target]
flowers.to_csv(folder / 'iris.csv', index=False)

print(flowers.head(), flowers.shape)
print(flowers.dtypes, flowers.isna().sum(), flowers.species.value_counts(), sep='\n')


def summary(df):
    t = df.describe().T.rename(columns={'50%': 'median'})
    t['count'] = t['count'].astype(int)
    t['R'] = t['max'] - t['min']
    t['IQR'] = t['75%'] - t['25%']
    return t


x = flowers.drop(columns='species')
stats = pd.concat([summary(samples), summary(x)])
groups = flowers.groupby('species').petal_length
by_species = groups.describe().rename(columns={'50%': 'median'})
by_species['count'] = by_species['count'].astype(int)
by_species['IQR'] = by_species['75%'] - by_species['25%']
by_species['n_le_4'] = groups.apply(lambda s: (s <= 4).sum())
by_species['share'] = by_species.n_le_4 / by_species['count']
stats.to_csv(folder / 'stats.csv')
by_species.to_csv(folder / 'species.csv')
print(stats.round(5).to_string(), by_species.round(5).to_string(), sep='\n')
ordered = np.sort(a)
print(ordered[:5], ordered[-5:])
print(stats.loc[samples.columns, 'std'].idxmax(), stats.loc[x.columns, 'IQR'].idxmax())

corr = x.corr()
corr.to_csv(folder / 'corr.csv')
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().dropna()
print(pairs, pairs.abs().idxmax())

length = groups.get_group('versicolor').to_numpy()
resamples = rng.choice(length, size=(1000, len(length)))
boot = pd.DataFrame({'mean': resamples.mean(axis=1), 'median': np.median(resamples, axis=1)})
boot.to_csv(folder / 'bootstrap.csv', index=False)
print(boot.describe())
