# Synthetic data

`make_multisource_regression` generates several sources that describe the same samples, together with
everything that is hidden in real data: concentrations, positions of the peaks and the best possible R². The notebook on
[individual models](../examples/01_individual_models.ipynb) explains the generation step by step.

```python
from auto_datafusion import make_multisource_regression

data = make_multisource_regression(
    n_samples=100,
    sources=3,
    n_features=[700, 31, 300],
    kinds=["counts", "spectral", "spectral"],
    roles=["complementary", "complementary", "noise"],
    random_state=0,
)
print({name: block.shape for name, block in data.X.items()})
print(data.y.head())
print(data.truth.peaks["source_1"])
```

## Roles of the sources

| Role | Information about `y` | Purpose |
|---|---|---|
| `complementary` | own analytes, besides the shared ones | fusion should improve the model |
| `redundant` | the same analytes as another source | fusion should bring little |
| `noise` | none | the source should be recognized as useless |

## How the data are generated

**1. Concentrations.** Each analyte *k* has a hidden concentration $z_{ik} \sim N(0, 1)$. There are `n_shared`
analytes seen by all informative sources and `n_unique` analytes for each complementary source.

**2. Target.** With random coefficients $c_k$ between 0.7 and 1.3:

$$s_i = 10 + \sum_k c_k f_k(z_{ik}) \qquad y_i = s_i + \varepsilon_i, \quad
Var(\varepsilon) = Var(s)\left(\frac{1}{R^2_{max}} - 1\right)$$

For `response="linear"`, $f_k(z) = z$. For `"nonlinear"`, the functions $z$, $(z^2 - 1)/\sqrt{2}$ and
$\tanh(2z)$ alternate among the analytes. The parameter `r2_max` is the expected R² of a perfect model.

**3. Signals.** Each analyte and each interferent (a peak unrelated to `y`) has a Gaussian peak $g_k$ on an axis
from 0 to 1. In the expressions, $b$ is a smooth baseline and $a_i = \exp(\text{scatter} \cdot N(0,1))$ is the
gain of the sample.

- `spectral`: $x_i = a_i\,[\sum_k (1 + 0.2 z_{ik})\, g_k + b] + d_i + noise$, with a random offset
  $d_i \sim N(0, \text{scatter}^2)$ and normal noise. `noise` is relative to the mean standard deviation of the
  pure signal.
- `counts`: $x_i \sim Poisson(a_i \cdot \text{intensity}\,[\sum_k e^{0.25 z_{ik}} g_k + b])$. Noise follows from
  counting statistics: a higher `intensity` means a lower relative noise.

## Detailed control

```python
from auto_datafusion import SourceSpec

sources = [
    SourceSpec("xrf", 700, kind="counts", intensity=2000),
    SourceSpec("nir", 200, kind="spectral", noise=0.05, scatter=0.2),
    SourceSpec("nir_copy", 100, role="redundant", redundant_of="nir"),
]
data = make_multisource_regression(sources=sources, response="nonlinear", random_state=1)
```

## Recipes

A recipe is a small JSON file with all parameters, from which the same data can be generated again. No data
need to be stored or distributed.

```python
from auto_datafusion import list_recipes, load_recipe

data.save_recipe("my_recipe.json")
same = load_recipe("my_recipe.json")
print(list_recipes())
```

| Bundled recipe | Content |
|---|---|
| `reference_linear` | 120 samples; counts (700), spectral (31) and noise (300) |
| `reference_nonlinear` | 200 samples, nonlinear response, two sources |
| `scatter` | 120 samples with strong variations of gain and offset |
| `redundant_sources` | 120 samples; the second source repeats the first |
| `small_sample` | 30 samples, to study instability |

The random generator is one whose sequence NumPy keeps between versions, and each source has its own stream.
Adding a source of noise therefore does not modify the other sources or the target.
