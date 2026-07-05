# Hyperparameter Sensitivity (mean ± std over seeds, minADE/minFDE/RMSE @ 5 s)

## GAT depth (heads=4, radius=50 m)

| # layers | params | minADE@5s | minFDE@5s | RMSE@5s |
|---|---|---|---|---|
| 1 | 664,159 | 0.631±0.012 | 1.054±0.020 | 5.109±0.064 |
| 2 | 714,079 | 0.611±0.006 | 0.991±0.016 | 4.519±0.091 |
| 3 | 763,999 | 0.600±0.008 | 0.948±0.020 | 4.349±0.059 |

## Attention heads (3 layers, radius=50 m)

| # heads | params | minADE@5s | minFDE@5s | RMSE@5s |
|---|---|---|---|---|
| 1 | 763,999 | 0.596±0.008 | 0.952±0.012 | 4.612±0.335 |
| 2 | 763,999 | 0.595±0.007 | 0.946±0.018 | 4.767±0.294 |
| 4 | 763,999 | 0.594±0.006 | 0.938±0.010 | 4.657±0.640 |
| 8 | 763,999 | 0.590±0.002 | 0.926±0.002 | 4.255±0.102 |

## Edge distance threshold (3 layers, 4 heads)

| radius (m) | avg degree | minADE@5s | minFDE@5s | RMSE@5s |
|---|---|---|---|---|