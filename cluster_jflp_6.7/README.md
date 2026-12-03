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

## Temps de calcul de DLP, énumération contre génération de colonnes (test 6.6)

`run_timing.sh` tire un échantillon d'états parmi les décisions des simulations (`results_6.6/*_policy.csv`) et résout
chacun depuis zéro, par énumération et par génération de colonnes, l'un après l'autre, avec un thread Gurobi.

```sh
./run_timing.sh one_pole 300
./run_timing.sh two_poles 300
./run_timing.sh three_poles 300
```

Dès qu'une décision d'une méthode dure plus de 10 minutes, le calcul est arrêté, la méthode est notée comme arrêtée
(`timing_6.6/<instance>.csv.stopped`) et le script repart avec l'autre méthode seule. Le résumé l'indique par une
ligne « STOPPED ». La limite se change avec la variable `TIME_LIMIT`, en secondes.

Chaque commande chronomètre les deux méthodes sur les mêmes états. On obtient donc le temps par génération de
colonnes à une sous-station et par énumération à deux et trois sous-stations, sans simuler de scénarios. Si les deux
méthodes donnent la même décision sur tous les états, les colonnes de coût de DLP (enum.) et de DLP (CG) sont les
mêmes.

À lancer seul sur la machine (aucun autre calcul en même temps), pour que les deux méthodes soient chronométrées dans
les mêmes conditions. Résultats dans `timing_6.6/<instance>.csv`, résumé à la fin de `timing_6.6/<instance>.out` :
temps moyen par décision et erreur standard, répartition construction / pricing / LP, et nombre d'états où les deux
méthodes donnent la même valeur du LP et la même décision. Une exécution interrompue reprend où elle s'était arrêtée.

## Cluster HPC de l'école (SLURM)

Le même dossier sert sur les deux clusters : `run_all.jl` sur l'ancien cluster (sans scheduler), `submit_hpc.slurm`
sur le HPC. Par défaut, `submit_hpc.slurm` lance le test 6.6 à cinq sous-stations, en 100 tâches de 10 scénarios,
20 à la fois, une tâche par cœur.

```sh
ssh prénom.nom@enpc.fr@master01-hpc
cd <dossier du dépôt>/cluster_jflp_6.7
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'          # une fois
srun --time=00:10:00 julia --project=. -e 'using Gurobi; Gurobi.Env(); println("licence OK")'   # test licence
mkdir -p logs
sbatch --array=0 submit_hpc.slurm        # d'abord une seule tâche, pour vérifier
sbatch --array=1-99%20 submit_hpc.slurm  # puis les autres
squeue -u $USER                          # suivi ; scancel <jobid> pour annuler
```

À cinq sous-stations, les groupes ne partagent pas leurs décisions (`SHARE_POLICY=0`, fixé dans `run_chunk.sh`) :
chaque fichier `_policy.csv` ne contient que les décisions de son groupe, quelques centaines de Ko.

## Borne par relaxation de l'information (IR), modèle complet

`run_ir.sh` calcule, avec les paramètres de 6.6, la valeur de DLP sur les 120 périodes et la borne IR sur les scénarios
1 à 1000 des simulations. Résultats dans `results_ir/`.

```sh
chmod +x run_ir.sh
screen -S ir
./run_ir.sh all one_pole 10        # duales de DLP, puis 1000 scénarios, 10 groupes de 50 en parallèle
./run_ir.sh all three_poles 10     # idem pour trois sous-stations
```

- `results_ir/<instance>_dlp.txt` : valeur de DLP sur 20 ans (ligne `dlp`).
- `results_ir/<instance>_<premier>.csv` : une ligne par scénario, colonne `penalized` = valeur du problème interne.
  La borne IR est la moyenne de cette colonne.
- `IR_TIME_LIMIT=600 ./run_ir.sh all three_poles 10` limite le MILP d'un scénario à 600 s (la borne du MILP est alors
  retenue, qui reste une borne valide).

Moyenne et erreur standard :
```sh
cat results_ir/three_poles_*.csv | grep -v scenario | awk -F, '{s+=$3; q+=$3*$3; n++} END {m=s/n; printf "%d scénarios, IR = %.2f ± %.2f\n", n, m, sqrt((q/n-m*m)/(n-1))}'
```
