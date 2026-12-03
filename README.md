# Traccia ML-2 - Ritardi nelle consegne a domicilio

Scrivere un programma Python che addestri e valuti un classificatore (albero decisionale) per prevedere se una consegna a domicilio arriverà in ritardo. Il file `data/consegne.csv` contiene gli ordini di un servizio di consegna di cibo, con le caratteristiche dell'ordine, del tragitto e del corriere. I dati sono sintetici.

L'obiettivo didattico è confrontare un albero senza limiti, un albero ottimizzato e un albero poco profondo, osservando overfitting e interpretabilità.

## Dataset

Il file `data/consegne.csv` contiene 2000 righe. Circa il 30% delle consegne è in ritardo (`si`), il restante 70% è puntuale (`no`).

| Campo | Descrizione |
|---|---|
| `order_id` | Identificativo dell'ordine. Da escludere dalle feature. |
| `distance_km` | Distanza del tragitto, in km (1 decimale). |
| `hour` | Ora dell'ordine, intero tra 11 e 23. |
| `day_type` | Tipo di giorno: `feriale` o `weekend`. |
| `weather` | Condizioni meteo: `sereno`, `nuvoloso`, `pioggia`. |
| `traffic_level` | Livello di traffico: `basso`, `medio`, `alto`. Circa il 4% di valori mancanti. |
| `vehicle` | Mezzo del corriere: `bici`, `scooter`, `auto`. |
| `n_items` | Numero di articoli dell'ordine. |
| `prep_time_min` | Tempo di preparazione stimato, in minuti. |
| `courier_experience_months` | Esperienza del corriere, in mesi. Circa il 5% di valori mancanti. |
| `in_ritardo` | Variabile target: `si` se la consegna è in ritardo, `no` altrimenti. |

## Elaborazioni richieste

1. Caricare i dati con `pandas`. Separare le feature (tutte le colonne tranne `order_id` e `in_ritardo`) dal target `in_ritardo`.
2. Suddividere i dati con `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`.
3. Definire il preprocessing con un `ColumnTransformer`, con le colonne nell'ordine del dataset (prima le numeriche, poi le categoriche):
   - numeriche (`distance_km`, `hour`, `n_items`, `prep_time_min`, `courier_experience_months`): `SimpleImputer(strategy="median")`, senza scaling;
   - categoriche (`day_type`, `weather`, `traffic_level`, `vehicle`): `SimpleImputer(strategy="most_frequent")` e `OneHotEncoder(handle_unknown="ignore")`.
4. Valutare sul test set una baseline `DummyClassifier(strategy="most_frequent")`.
5. Addestrare un albero senza limiti, `DecisionTreeClassifier(random_state=42)`, in una `Pipeline` con il preprocessing. Calcolare l'accuracy sul train set e sul test set e commentare la differenza (overfitting).
6. Ottimizzare un `DecisionTreeClassifier(random_state=42)` in una `Pipeline` con `GridSearchCV` (`refit=True`), con `scoring="balanced_accuracy"` e `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, sulla griglia:
   - `max_depth`: `[2, 3, 4, 5, 6, 8, 10, None]`;
   - `min_samples_leaf`: `[1, 5, 10, 20]`;
   - `criterion`: `["gini", "entropy"]`.
7. Valutare il modello ottimizzato sul test set: accuracy, balanced accuracy e matrice di confusione (righe: classe reale, colonne: classe predetta, ordine `no`, `si`).
8. Stampare le 5 feature più importanti del modello ottimizzato (`feature_importances_`), con i nomi ottenuti da `get_feature_names_out()` del preprocessing.
9. Addestrare un albero con `max_depth=3` (gli altri parametri ai valori predefiniti, `random_state=42`) nella stessa `Pipeline`. Stamparne le regole con `export_text` e confrontare le sue metriche sul test set con quelle del modello ottimizzato (compromesso tra accuratezza e interpretabilità).
10. Per ogni modello (`dummy`, `albero_senza_limiti`, `albero_ottimizzato`, `albero_profondita_3`) salvare una riga in `results.csv`. Per il modello ottimizzato `cv_balanced_accuracy` è il punteggio medio della migliore configurazione di `GridSearchCV`; per gli altri è la media della balanced accuracy ottenuta con `cross_val_score` sul train set, con lo stesso `StratifiedKFold`. Per `dummy` e `albero_senza_limiti` la colonna `best_params` vale `-`. Scrivere `best_params` nella forma `nome=valore`, separando più iperparametri con `; ` (ad esempio `criterion=gini; max_depth=4`).

## Organizzazione del codice

Il codice è diviso in quattro file `.py`. Nomi e firme delle funzioni sono suggeriti e vanno concordati dalla coppia.

- `config.py`: costanti condivise (percorso del CSV, `RANDOM_STATE = 42`, elenchi delle colonne, griglia degli iperparametri).
- `preprocessing.py` (studente A): caricamento dei dati, separazione di feature e target, hold-out, costruzione del preprocessing. Funzioni suggerite: `load_data`, `split_data`, `build_preprocessor`. Non addestra modelli.
- `models.py` (studente B): costruzione della `Pipeline`, addestramento di baseline e alberi, ricerca degli iperparametri, valutazione e importanza delle feature. Funzioni suggerite: `build_pipeline`, `tune_model`, `evaluate_model`. Non legge né scrive file e non interagisce con l'utente.
- `main.py` (entrambi): integra i moduli, stampa i risultati a terminale e salva `results.csv`.

Output: terminale e `results.csv`, con le colonne `model,best_params,cv_balanced_accuracy,train_accuracy,test_accuracy,test_balanced_accuracy` e valori numerici scritti con 3 decimali.

## Relazione

Completare `REPORT.md` (già presente nel repository come modello), al massimo circa una pagina:

- tabella dei risultati;
- risposte brevi alle tre domande:
  1. perché l'albero senza limiti ha prestazioni così diverse su train e test;
  2. quali regole trova l'albero con `max_depth=3` e se sono ragionevoli per un servizio di consegne;
  3. perché per gli alberi lo scaling non è necessario e quali variabili risultano irrilevanti;
- breve descrizione del conflitto risolto durante l'integrazione (quale file, come è stato risolto).

## Linee guida per lo svolgimento

- Svolgere l'esercitazione in coppia. Lo studente A sviluppa `preprocessing.py`, lo studente B sviluppa `models.py`; `config.py` e `main.py` sono in comune.
- Utilizzare Python con `pandas`, `scikit-learn` e, se utile, `matplotlib` (vedere `requirements.txt`). Il codice consegnato deve essere in file `.py`, non in notebook.
- È preferibile un programma eseguibile che svolga solo parte delle elaborazioni piuttosto che un programma completo ma non funzionante.

### Preparazione del repository

- Effettuare un fork del repository (un fork per coppia) e aggiungere il secondo studente come collaboratore. Clonare il fork su entrambi i computer.
- Prima di iniziare, concordare l'interfaccia dei due moduli: nomi delle funzioni, parametri, strutture dati e valori restituiti.
- Uno solo dei due studenti riporta l'interfaccia concordata nella sezione "Interfaccia concordata" di questo file, crea `config.py` con le costanti comuni (ad esempio `DATA_PATH` e `RANDOM_STATE = 42`), quindi effettua commit e push su `main`. L'altro studente esegue `git pull` prima di iniziare.

### Sviluppo

- Ciascuno studente crea il proprio branch a partire da `main` aggiornato: `preprocessing` per lo studente A, `modelling` per lo studente B.
- Lavorare per piccoli passi, con commit frequenti e messaggi descrittivi (ad esempio "Aggiunge one-hot encoding delle variabili categoriche", non "modifiche"). Effettuare push regolarmente.
- Ciascuno studente aggiunge in fondo a `config.py`, nel proprio branch, le costanti di cui ha bisogno (ad esempio `TEST_SIZE = 0.2` per A, `MAX_DEPTHS = [2, 3, 4, 5, 6, 8, 10, None]` per B).
- Verificare il proprio modulo anche in modo indipendente, con dati di prova semplici, prima dell'integrazione.

### Integrazione

- Ciascuno studente apre sul fork una pull request dal proprio branch verso `main`. L'altro studente la rivede, lascia almeno un commento e, se è tutto corretto, effettua il merge.
- Dopo il primo merge, la seconda pull request presenterà con ogni probabilità un conflitto in `config.py`. Risolverlo mantenendo le costanti di entrambi (ad esempio aggiornando il branch con `git merge main`, correggendo il file e completando il merge con un commit), quindi effettuare push e completare la pull request.
- Sviluppare `main.py` in un branch `integration`, verificare il programma completo sui dati forniti e integrarlo in `main` con una pull request rivista dall'altro studente.
- Completare `REPORT.md` e marcare la versione finale con il tag `v1.0` (`git tag v1.0`, poi `git push origin v1.0`).

### Consegna

- Entro la scadenza indicata dal docente, aprire una pull request dal `main` del fork verso il `main` di questo repository, indicando nel titolo i cognomi dei due studenti.
- Non effettuare il merge della pull request e non modificare il branch consegnato dopo la scadenza.
- La valutazione considera il codice, la relazione e la storia del repository: entrambi gli studenti devono comparire con commit significativi e le pull request interne devono essere visibili nel fork.

## Esempio di risultato

```text
Righe: 2000 | train: 1600 | test: 400
Distribuzione classi: {'no': 0.702, 'si': 0.298}

Baseline Dummy (most_frequent), test
  accuracy:          0.703
  balanced accuracy: 0.500

Albero senza limiti
  accuracy train: 1.000 | accuracy test: 0.812
  balanced accuracy test: 0.779
  profondita: 18 | foglie: 250

Albero ottimizzato (GridSearchCV)
  migliori iperparametri: {'criterion': 'entropy', 'max_depth': 5, 'min_samples_leaf': 5}
  balanced accuracy CV: 0.858

  Test
  accuracy:          0.838
  balanced accuracy: 0.831
  matrice di confusione (righe: reale no/si, colonne: predetto no/si):
[[238  43]
 [ 22  97]]

5 feature piu' importanti (albero ottimizzato):
  num__distance_km                    0.233
  cat__vehicle_bici                   0.215
  num__prep_time_min                  0.184
  cat__weather_pioggia                0.153
  cat__traffic_level_alto             0.144


Albero con max_depth=3, test
  accuracy:          0.815
  balanced accuracy: 0.767
  matrice di confusione:
[[249  32]
 [ 42  77]]

Regole dell'albero con max_depth=3:
|--- num__prep_time_min <= 24.50
|   |--- cat__vehicle_bici <= 0.50
|   |   |--- cat__weather_pioggia <= 0.50
|   |   |   |--- class: no
|   |   |--- cat__weather_pioggia >  0.50
|   |   |   |--- class: no
|   |--- cat__vehicle_bici >  0.50
|   |   |--- num__distance_km <= 4.05
|   |   |   |--- class: no
|   |   |--- num__distance_km >  4.05
|   |   |   |--- class: si
|--- num__prep_time_min >  24.50
|   |--- num__distance_km <= 4.05
|   |   |--- cat__weather_pioggia <= 0.50
|   |   |   |--- class: no
|   |   |--- cat__weather_pioggia >  0.50
|   |   |   |--- class: si
|   |--- num__distance_km >  4.05
|   |   |--- cat__vehicle_bici <= 0.50
|   |   |   |--- class: si
|   |   |--- cat__vehicle_bici >  0.50
|   |   |   |--- class: si
```

```csv
model,best_params,cv_balanced_accuracy,train_accuracy,test_accuracy,test_balanced_accuracy
dummy,-,0.500,0.703,0.703,0.500
albero_senza_limiti,-,0.763,1.000,0.812,0.779
albero_ottimizzato,criterion=entropy; max_depth=5; min_samples_leaf=5,0.858,0.871,0.838,0.831
albero_profondita_3,max_depth=3,0.776,0.831,0.815,0.767
```

Differenze minime (alla terza cifra decimale) possono dipendere dalla versione delle librerie.

## Estensioni facoltative

- Calcolare la `permutation_importance` sul test set e confrontarla con l'importanza `feature_importances_` del modello.
- Disegnare l'albero con `max_depth=3` con `plot_tree` e salvarlo in un file PNG.
- Ripetere l'addestramento con `class_weight="balanced"` e valutarne l'effetto sul recall della classe `si`.

## Interfaccia concordata

Da completare a cura della coppia (vedere "Linee guida per lo svolgimento").
