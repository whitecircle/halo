# Dataset validation report

**Automated data checks passed.**

## Inputs

All paths and SHA-256 fingerprints are recorded in the accompanying JSON report.
This report checks data only; it does not verify Halo runtime compatibility or licensing.

## Files

| Split | SFT | DPO | Evaluation |
|---|---:|---:|---:|
| train | 2326 | 2326 | 2326 |
| val | 300 | 300 | 300 |
| test | 300 | 300 | 300 |

## Structure

```json
{
  "train": {
    "sft_rows": 2326,
    "dpo_rows": 2326,
    "evaluation_rows": 2326,
    "errors": [],
    "rejected_rule_failures": {
      "mood_precision": 1416,
      "no_hallucination": 357,
      "no_duplicates": 328,
      "exact_count": 349,
      "artist_rule_ok": 314,
      "genre_rule_ok": 65
    }
  },
  "val": {
    "sft_rows": 300,
    "dpo_rows": 300,
    "evaluation_rows": 300,
    "errors": [],
    "rejected_rule_failures": {
      "artist_rule_ok": 77,
      "mood_precision": 171,
      "no_hallucination": 45,
      "exact_count": 48,
      "no_duplicates": 39,
      "genre_rule_ok": 10
    }
  },
  "test": {
    "sft_rows": 300,
    "dpo_rows": 300,
    "evaluation_rows": 300,
    "errors": [],
    "rejected_rule_failures": {
      "genre_rule_ok": 7,
      "mood_precision": 157,
      "no_hallucination": 37,
      "artist_rule_ok": 81,
      "no_duplicates": 51,
      "exact_count": 47
    }
  }
}
```

## Dpo Pairs

```json
{
  "train": {
    "rows": 2326,
    "chosen_ok": 2326,
    "rejected_differs": 2326,
    "rejected_breaks_rule": 2326,
    "errors": []
  },
  "val": {
    "rows": 300,
    "chosen_ok": 300,
    "rejected_differs": 300,
    "rejected_breaks_rule": 300,
    "errors": []
  },
  "test": {
    "rows": 300,
    "chosen_ok": 300,
    "rejected_differs": 300,
    "rejected_breaks_rule": 300,
    "errors": []
  }
}
```

## Leakage

```json
{
  "train_vs_val": {
    "shared_requests": 0,
    "shared_songs": 0,
    "shared_artists": 0
  },
  "train_vs_test": {
    "shared_requests": 0,
    "shared_songs": 0,
    "shared_artists": 0
  },
  "val_vs_test": {
    "shared_requests": 0,
    "shared_songs": 0,
    "shared_artists": 0
  }
}
```

## Near Duplicates

```json
{
  "train_vs_val": {
    "pairs_above_threshold": 18,
    "of_requests": 285
  },
  "train_vs_test": {
    "pairs_above_threshold": 17,
    "of_requests": 279
  },
  "val_vs_test": {
    "pairs_above_threshold": 3,
    "of_requests": 279
  }
}
```

## Lengths

```json
{
  "train": {
    "unit": "tokens",
    "min": 1252,
    "median": 1501,
    "p95": 1638,
    "p99": 1708,
    "max": 1781
  },
  "val": {
    "unit": "tokens",
    "min": 1286,
    "median": 1496,
    "p95": 1634,
    "p99": 1730,
    "max": 1762
  },
  "test": {
    "unit": "tokens",
    "min": 1287,
    "median": 1498,
    "p95": 1613,
    "p99": 1649,
    "max": 1679
  }
}
```

## Dpo Lengths

```json
{
  "train": {
    "chosen": {
      "unit": "tokens",
      "min": 1252,
      "median": 1501,
      "p95": 1638,
      "p99": 1708,
      "max": 1781
    },
    "rejected": {
      "unit": "tokens",
      "min": 1170,
      "median": 1485,
      "p95": 1630,
      "p99": 1700,
      "max": 1782
    }
  },
  "val": {
    "chosen": {
      "unit": "tokens",
      "min": 1286,
      "median": 1496,
      "p95": 1634,
      "p99": 1730,
      "max": 1762
    },
    "rejected": {
      "unit": "tokens",
      "min": 1239,
      "median": 1481,
      "p95": 1641,
      "p99": 1700,
      "max": 1746
    }
  },
  "test": {
    "chosen": {
      "unit": "tokens",
      "min": 1287,
      "median": 1498,
      "p95": 1613,
      "p99": 1649,
      "max": 1679
    },
    "rejected": {
      "unit": "tokens",
      "min": 1196,
      "median": 1474,
      "p95": 1605,
      "p99": 1644,
      "max": 1693
    }
  }
}
```

Character TF-IDF flags are lexical similarity checks, not a proof of semantic separation.
Original datasets were read only. Targets are rule-generated, not human preferences.
