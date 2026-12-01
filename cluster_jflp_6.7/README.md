# JFLP, 1000 scénarios, paramètres des sections 6.6 et 6.7 de coupling_analysis

Simulation de la politique JFLP sur 20 ans (120 périodes), pour une sous-station (`one_pole`, énumération), deux
sous-stations (`two_poles`, génération de colonnes) et trois sous-stations (`three_poles`, génération de colonnes).

Paramètres communs aux deux tests, fixés dans `run_chunk.sh` :

- réparations possibles dès le jour 1, jours sans pénalités déclarables seulement à partir du jour 16 ;
- pas de 15 jours ;
- un composant maintenu suit ensuite la transition d'un composant à l'état 1 non maintenu ;
- coût de réparation de la protection incendie de 0,1 ;
- pas d'interdiction des réparations simultanées sur une sous-station ;
- 1 thread Gurobi par simulation.

| Test | Quota | Horizon fluide | Dossier des résultats |
|---|---|---|---|
| `6.6` | renouvelé tous les ans | 6 périodes (1 an) | `results_6.6/` |
| `6.7` | renouvelé tous les 2 ans | 12 périodes (2 ans) | `results/` |

Les deux tests ont des dossiers de résultats séparés. Les décisions mémorisées dans les fichiers `_policy.csv`
dépendent des paramètres et ne doivent jamais passer d'un test à l'autre.

## Installation (une fois)

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

Si `~/gurobi.lic` existe, `run_chunk.sh` l'utilise comme licence Gurobi.

## Lancement (cluster sans scheduler)

Dans un screen, depuis ce dossier :

```sh
screen -S jflp66
julia run_all.jl 6.6 10
```

puis Ctrl-a d pour se détacher, et `screen -d -r jflp66` pour revenir.

- `6.6` est le test, `10` le nombre de calculs en parallèle.
- Sans autre argument, les trois instances sont lancées, trois sous-stations d'abord (groupes de 20 scénarios),
  puis deux (groupes de 25), puis une (groupes de 50). `julia run_all.jl 6.6 10 two_poles` ne lance qu'une instance.
- Relancer la même commande reprend là où le calcul s'est arrêté.
- Un seul groupe à la main : `./run_chunk.sh 6.6 three_poles 1 20`.

Pour arrêter : Ctrl-c dans le screen, puis
`pkill -u $USER -f run_all.jl; pkill -u $USER -f run_chunk.sh; pkill -u $USER -f sim_range.jl`.

## Résultats

Dans le dossier du test, pour chaque groupe :

- `<instance>_<méthode>_<premier>_periods.csv` contient une ligne par période. La colonne `penalty` plus la colonne
  `replacement_cost` donnent le coût.
- `_solves.csv` contient une ligne par décision nouvelle, avec son temps total, celui du pricing et celui des LP.
- `_policy.csv` contient les décisions déjà calculées, partagées entre les groupes d'une même instance.
- Le journal est dans `.out` et les erreurs dans `.err`.

## Temps attendus (PC local, 1 thread, test 6.6)

- Une sous-station : quelques secondes par scénario.
- Deux sous-stations : 2 à 5 minutes par scénario.
- Trois sous-stations : environ 12 minutes par scénario au début, moins ensuite grâce aux décisions déjà calculées.

Avec 10 calculs en parallèle, compter environ un jour pour les 3000 scénarios.
