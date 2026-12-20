"""Ablations and controls, each written as an edit of ``models/proposed.py``.

Every file reuses the building blocks of the proposed method
(``PathwayEncoder``, ``CrossAttention``, ``Gate``) and changes only the part
named in its docstring. Construction order follows the proposed model, so the
same seed gives the same initial weights for the parts that are shared.
"""
