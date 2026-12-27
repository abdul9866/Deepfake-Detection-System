# Checkpoints Directory

Place trained `.pt` checkpoints here (for example `xception_best.pt`).

Expected checkpoint dictionary format produced by `src/models/trainer.py`:
- `model_state_dict`
- `architecture` (`"xception"`)
- `num_classes` (`2`)
- `input_size` (`299`)
- `epoch`
- `best_metric_name` / `best_metric_value`
- `config`
- `is_smoke_test` (`False` for real training runs; `True` for synthetic pipeline smoke tests)
- `trained_on_dataset`
- `created_at`

Note: Checkpoints flagged with `is_smoke_test: true` are clearly warned about in the UI and evaluation scripts so synthetic test weights are never mistaken for real forensic models.
