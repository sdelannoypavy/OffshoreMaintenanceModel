# JFLP, 1000 scénarios, paramètres de la section 6.7 de coupling_analysis

Simulation de la politique JFLP sur 20 ans (120 périodes) pour une sous-station (`one_pole`, énumération) et trois
sous-stations (`three_poles`, génération de colonnes). Les paramètres sont ceux de la section 6.7. Ils sont fixés dans `run_chunk.sh` :

- réparations dès le jour 1 et jours sans pénalités à partir du jour 16 ;
- quota renouvelé tous les 2 ans ;
- horizon fluide de 12 périodes ;
- pas de 15 jours ;
- coût de la protection incendie de 0,1 ;
- un composant maintenu suit la transition de l'état 1 ;
- pas d'interdiction des réparations simultanées ;
- 1 thread Gurobi par simulation.

## Installation (une fois)

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

Gurobi doit avoir une licence valide sur les nœuds de calcul (variable `GRB_LICENSE_FILE`, ou module Gurobi du
cluster avec `GUROBI_HOME`). Le Manifest a été produit avec Julia 1.12.7. Avec une autre version, supprimer
`Manifest.toml` avant `Pkg.instantiate()`.

## Lancement

Tous les groupes, `n` à la fois (ici 40), depuis le dossier, en arrière-plan pour que le calcul survive à la
fermeture de la fenêtre :

```sh
nohup julia run_all.jl 40 > run_all.log 2>&1 &
```

Ou depuis une fenêtre Julia ouverte dans le dossier (le calcul s'arrête si la fenêtre est fermée) :

```julia
include("run_all.jl"); run_all(40)
```

Les 100 groupes de trois sous-stations (10 scénarios) passent avant les 20 groupes d'une sous-station (50 scénarios).
`julia run_all.jl 40 one_pole` ne lance qu'une instance. Relancer la même commande reprend là où le calcul s'est
arrêté. Un seul groupe : `./run_chunk.sh three_poles 1 10`.

## Résultats

Dans `results/`, pour chaque groupe :

- `<instance>_<méthode>_<premier>_periods.csv` contient une ligne par période. La colonne `penalty` plus la colonne `replacement_cost` donnent le coût.
- `_solves.csv` contient une ligne par décision nouvelle, avec son temps total, celui des MILP de pricing et celui des LP.
- `_policy.csv` contient les décisions déjà calculées.
- Le journal est dans `.out` et les erreurs dans `.err`.

Les groupes d'une même instance se partagent leurs décisions par les fichiers `_policy.csv`. `results/` doit donc être
sur un système de fichiers partagé. Un groupe relancé garde ses scénarios terminés et ses décisions. Un scénario est
terminé s'il a ses 120 lignes.

## Temps attendu (PC local, 1 thread)

- Une sous-station : environ 1 s par décision nouvelle, 1 à 2 minutes par scénario au début, moins ensuite grâce
  aux décisions déjà calculées.
- Trois sous-stations : environ 30 à 90 s par décision nouvelle, et la plupart des décisions sont nouvelles, soit de
  l'ordre de 1 à 3 heures par scénario. Un groupe de 10 scénarios peut donc dépasser 24 heures. Il suffit alors de
  relancer le même groupe.
