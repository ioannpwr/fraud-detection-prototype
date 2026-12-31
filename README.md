# Prototyp systemu wspomagania decyzji w detekcji nadużyć transakcyjnych

Kod do pracy inżynierskiej. Porównuje autoenkoder, Isolation Forest i One-Class SVM
(bez etykiet) z regresją logistyczną i XGBoost (z etykietami) na zbiorze
IEEE-CIS Fraud Detection, wyznacza progi decyzyjne z modelu kosztów i zapisuje
kolejkę alertów z wyjaśnieniami.

## Dane

Pliki `train_transaction.csv` i `train_identity.csv` ze strony konkursu
<https://www.kaggle.com/competitions/ieee-fraud-detection/data> należy umieścić
w katalogu `data/raw/`. Danych nie ma w repozytorium.

## Uruchomienie

```bash
uv sync
make test
make run
```

`make run` wykonuje uczenie i ocenę. Sama ocena na zapisanych wynikach modeli:
`make evaluate`.

## Struktura

| Moduł | Zadanie |
|---|---|
| `data.py` | wczytanie i połączenie tabel, podział czasowy |
| `history.py` | cechy historii karty w oknach czasu |
| `features.py` | kodowanie, redukcja zmiennych V, macierz dla drzew i macierz gęsta |
| `autoencoder.py` | autoenkoder i błąd rekonstrukcji |
| `models.py` | regresja logistyczna, XGBoost, Isolation Forest, One-Class SVM |
| `evaluation.py` | miary jakości, przedziały bootstrap, ocena przy udziale alertów |
| `costs.py` | model kosztów, progi, strefy decyzyjne |
| `explain.py` | powody alertu |
| `pipeline.py` | przebieg uczenia i oceny |
| `plots.py`, `eda.py` | wykresy i statystyki zbioru |
| `synthetic.py` | dane syntetyczne o tej samej strukturze, używane w testach |

## Wyniki

Katalog `outputs/`: `results.json` (miary i koszty), `train_meta.json`
(konfiguracja i przebieg uczenia), `scores.parquet` (wyniki ryzyka),
`alert_queue.csv` (kolejka alertów), `figures/` (wykresy).
