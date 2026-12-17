"""Compatibility shim. Implementation lives in train.baselines_matched."""

from train.baselines_matched import (
    MOXGATE_CONFIGS,
    _run_batch_model_fold,
    main,
)

if __name__ == "__main__":
    main()
