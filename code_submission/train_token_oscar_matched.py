"""Compatibility shim. Implementation lives in train.token_oscar_matched."""

from train.token_oscar_matched import (
    COHORTS,
    MATCHED_MAX_EPOCHS,
    _read_split_matrix,
    _stems,
    build_token_oscar,
    load_fold,
    main,
)

if __name__ == "__main__":
    main()
