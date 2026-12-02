# Dataset

Put the course project pickle files in this folder (they are not committed because of their size):

| File | Content | Size |
|---|---|---|
| `mon_standard.pkl` | 95 monitored sites × 10 subpages (URLs) × 20 visits = 19,000 traces | ~683 MB |
| `unmon_standard10.pkl` | 10,000 unmonitored traces (one visit per site) | ~408 MB |

Source: the course shared drive (Lecture note 5-2, course project dataset).

Each trace is a list of signed timestamps: the absolute value is the time in seconds,
the sign is the direction (+ outgoing, − incoming).
