# AGENTS.md

## Présentation du projet

Ce projet est un repo pour un cours sur le Reinforcement Learning. Le fichier `PROJET.md` contient les consignes et le plan détaillé du projet.

## Règles et conventions

- Ce projet utilise `uv` comme gestionnaire de dépendances.
- Le code et les commentaires sont en anglais mais les cellules markdown sont en français avec des titres en Sentence case.
- Le code est réalisé dans des fichiers Python au format Jupytext. 
- Les fichiers Python doivent éviter d'interagir avec l'utilisateur lors de leur exécution.
- Pour la transformation de données, privilégier l'utilisation de la bibliothèque `polars` plutôt que `pandas`.
- Pour la visualisation, privilégier `altair` plutôt que `matplotlib`.
- Pour la visualisation, ne pas sauvegarder les figures mais préparer le code permettant de les afficher.
- Utiliser les cellules markdown pour commenter les étapes et analyser les résultats.
- Éviter les usages de print inutiles : print("Téléchargement en cours...") dans une cellule de 4 lignes est à éviter. Préférer une cellule markdown : ### Téléchargement du fichier

## Conventions de codage

- Faire usage des type hints Python dans le code.
- Faire usage des expressions Polars pour les transformations de données.
- Penser à une approche Notebook plutôt que script.
- Limiter l'usage de print si l'objet peut être retourné en fin de cellule directement.
- Utiliser du code concis et standardisé pour les visualisations: 
    - Titre en Sentence case.
    - Pas de légende pour les axes si elle est évidente.
    - Pas de couleur custom ou linewidth inutile.
    - Formatter les dates, pourcentages et autres unités.
    - Si la donnée a besoin d'être transformée spécifiquement pour une visualisation, utiliser une variable temporaire `df_temp`.

Exemples d'applications des conventions :

```python
import polars as pl
from polars._typing import PythonLiteral

IntoExpr = PythonLiteral | pl.Expr | pl.Series


def parse_into_expression(expr: IntoExpr) -> pl.Expr:
    """Parse a literal or expression into a Polars expression."""
    if isinstance(expr, str):
        return pl.col(expr)
    if isinstance(expr, pl.Expr):
        return expr
    return pl.lit(expr)


def coverage(
    lower_bound: IntoExpr,
    upper_bound: IntoExpr,
    value: IntoExpr = "True Price",
) -> pl.Expr:
    """Return an expression to compute the coverage of an interval over values."""

    value = parse_into_expression(value)
    lower_bound = parse_into_expression(lower_bound)
    upper_bound = parse_into_expression(upper_bound)

    return (
        value.is_between(lower_bound, upper_bound)
        .mean()
        .mul(100)
        .round(1)
        .cast(pl.Utf8)
        + pl.lit("%")
    ).alias("Coverage")
---
### Évaluation des modèles
from metrics import coverage, mae, mape, mpe, pinball_loss, r2_score

dim = [
    None,
    # "regie",
    # "format",
    # "category",
    # "year",
    # 'code_region',
    # "code_departement",
    # 'type_iris'
    # pl.col("Interval Width").qcut(10, include_breaks=True).name.suffix(" Deciles"),
] # user can quickly switch between different dimensions for evaluation


df_test.group_by(dim).agg(
    pl.len().alias("Count"),
    mpe("True Price", "Predicted Price"),
    mae("True Price", "Predicted Price"),
    mape("True Price", "Predicted Price"),
    r2_score("True Price", "Predicted Price"),
    coverage("Lower Bound", "Upper Bound"),
    coverage(0, "Lower Bound").name.suffix(f" q_{q_low}"),
    coverage(0, "Upper Bound").name.suffix(f" q_{q_high}"),
    pinball_loss("True Price", "Lower Bound", q_low),
    pinball_loss("True Price", "Upper Bound", q_high),
    pl.col("Interval Width").mean().cast(pl.Int32),
).sort("Count", descending=True) 

### Visualisation des largeurs d'intervalles
alt.Chart(_df_temp).mark_rect(clip=True).encode(
    alt.X("Production year:Q").bin(maxbins=50),
    alt.Y("Interval Width CQR:Q").bin(maxbins=50),
    alt.Color("count()").scale(type="sqrt"),
).properties(title="CQR Interval Width vs Production year (Density Plot)") # no need for show() at the end of a cell
```

Si je te demande d'utiliser Myst ou MysTMD tu peux:
1. `uv add mystmd`
2. `> myst init`
3. te baser sur le fichier de configuration suivant: 

```yaml
# See docs at: https://mystmd.org/guide/frontmatter
version: 1
project:
  id: xx
  title: "Reinforcement Learning"
  # description:
  keywords: ["machine learning", "reinforcement learning"]
  github: "https://github.com/mathisdrn/reinforcement-learning/"
  date: 2026-02-04
  license:
    content: CC-BY-SA-4.0
    code: MIT
  authors: 
    - name: Mathis Derenne
      affiliation: M2 MIASHS - Université de Lyon
      github: mathisdrn
  requirements: 
    - pyproject.toml
    
  # toc is generated when using myst init or myst init --write-toc
  toc:
      - file: README.md
      # - file: src/
    
site:
  template: book-theme # demande moi si je souhaite utiliser article-theme ou book-theme
```
4. Exécuter `myst init --gh-pages`