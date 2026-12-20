"""Each file in ``models/variants`` must equal the flag-based build it replaces.

Same seed -> same initial weights (in construction order) and the same
outputs in eval mode and in train mode (same dropout draws). Synthetic data
and pathway specs, CPU only.

  python tests/test_variants_match_legacy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.moxgate import JointCrossAttention  # noqa: E402
from models.pathway_tokenizer import PathwayBottleneckToTokens, build_pathway_spec  # noqa: E402
from models.proposed import ProposedModel  # noqa: E402
from models.token_oscar import ALL_DIRECTED_EDGES, TokenCrossAttention, TokenOSCARModel  # noqa: E402
from models.variants.all_to_all import AllToAllModel  # noqa: E402
from models.variants.coattn_bidir import CoAttnBidirModel  # noqa: E402
from models.variants.concat import ConcatModel  # noqa: E402
from models.variants.decoder_primary import DecoderPrimaryModel  # noqa: E402
from models.variants.fixed_gate import FixedGateModel  # noqa: E402
from models.variants.hallmark_tokens import HallmarkTokensModel  # noqa: E402
from models.variants.linear_one_vector import LinearOneVectorModel  # noqa: E402
from models.variants.moxgate_joint import MoXGATEJointModel  # noqa: E402
from models.variants.moxgate_pathway import MoXGATEPathwayModel  # noqa: E402
from models.variants.no_gate import NoGateModel  # noqa: E402
from models.variants.no_pathway import NoPathwayModel  # noqa: E402
from models.variants.no_residual import NoResidualModel  # noqa: E402
from models.variants.reverse_order import ReverseOrderModel  # noqa: E402
from models.variants.single_omic import SingleOmicModel  # noqa: E402
from models.variants.vit_chunks import ViTChunksModel  # noqa: E402

OMICS = ("mRNA", "CNV", "Proteomics")
DIMS = {"mRNA": 300, "CNV": 280, "Proteomics": 40}
NUM_CLASSES = 4
COMMON = dict(num_classes=NUM_CLASSES, fusion_hidden=128, dropout=0.4, lr=2e-4, weight_decay=1e-5)
LEGACY = dict(
    input_dims=DIMS,
    num_classes=NUM_CLASSES,
    num_tokens=256,
    token_dim=32,
    d_mid=256,
    n_heads=4,
    n_layers=2,
    fusion_hidden=128,
    dropout=0.4,
    lr=2e-4,
    weight_decay=1e-5,
    use_cross_attention=True,
    use_gated_fusion=True,
    use_original_for_proteomics=True,
    cross_order=("CNV", "mRNA", "Proteomics"),
    num_tokens_per_omic={"Proteomics": 16},
    encoder_type="pathway_bottleneck",
    pathway_unmapped_dim_per_omic={"mRNA": 64, "CNV": 64, "Proteomics": 16},
)


def _specs(num_pathways: int, seed: int) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(400)]
    db = {f"P{p:04d}": set(rng.choice(genes, size=12, replace=False)) for p in range(num_pathways)}
    return {name: build_pathway_spec([f"G{i}" for i in rng.permutation(400)[: DIMS[name]]], db) for name in OMICS}


PW = _specs(60, 0)
HALLMARK = _specs(50, 1)


def legacy(**overrides) -> TokenOSCARModel:
    kwargs = dict(LEGACY, pathway_specs=PW)
    kwargs.update(overrides)
    return TokenOSCARModel(**kwargs)


class LegacyDecoderPrimary(torch.nn.Module):
    """Verbatim copy of the old ``DecoderPrimaryCross`` from run_foreign_cross.py."""

    def __init__(self):
        super().__init__()
        self.encoders = _legacy_pw_encoders(0.4)
        self.cross = TokenCrossAttention(embed_dim=32, num_heads=4, dropout=0.4)
        self.gate = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.Sigmoid())
        self.classifier = _classifier(32 * 3)

    def forward(self, batch):
        z = {n: self.encoders[n](batch[n]) for n in self.encoders}
        kv = torch.cat([z["CNV"], z["Proteomics"]], dim=1)
        enh = self.cross(query=z["mRNA"], key_value=kv)
        g = self.gate(torch.cat([z["mRNA"], enh], dim=-1))
        ft = g * enh + (1.0 - g) * z["mRNA"]
        return self.classifier(torch.cat([ft.mean(1), z["CNV"].mean(1), z["Proteomics"].mean(1)], dim=-1))


class LegacyMoXGATEJoint(torch.nn.Module):
    """Verbatim copy of the old ``PathwayMoXGATEJoint`` from run_foreign_cross.py."""

    def __init__(self):
        super().__init__()
        self.encoders = _legacy_pw_encoders(0.4)
        self.joint = JointCrossAttention(embed_dim=32, n_heads=4, dropout=0.1)
        self.modality_logits = torch.nn.Parameter(torch.zeros(3))
        self.classifier = _classifier(32)

    def forward(self, batch):
        pooled = torch.stack([self.encoders[n](batch[n]).mean(dim=1) for n in OMICS], dim=1)
        w = torch.softmax(self.modality_logits, dim=0)
        return self.classifier(torch.einsum("m,bme->be", w, self.joint(pooled)))


class LegacyMoXGATEPathway(torch.nn.Module):
    """Verbatim copy of the old ``PathwayMoXGATEModel`` from run_suite.py (MoXGATE config values)."""

    def __init__(self):
        super().__init__()
        self.encoders = _legacy_pw_encoders(0.1)
        self.modality_attn = torch.nn.ModuleDict(
            {n: torch.nn.MultiheadAttention(32, 8, dropout=0.1, batch_first=True) for n in OMICS}
        )
        self.joint_cross_attn = JointCrossAttention(embed_dim=32, n_heads=32, dropout=0.1)
        self.modality_logits = torch.nn.Parameter(torch.zeros(3))
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(32, 128), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, batch):
        latents = []
        for n in OMICS:
            x = self.encoders[n](batch[n])
            latents.append(self.modality_attn[n](x, x, x, need_weights=False)[0] + x)
        fused_tokens = self.joint_cross_attn(torch.cat(latents, dim=1))
        splits = torch.split(fused_tokens, [256, 256, 16], dim=1)
        fused_per_omic = torch.stack([s.mean(dim=1) for s in splits], dim=1)
        w = torch.softmax(self.modality_logits, dim=0)
        return self.classifier(torch.einsum("m,bme->be", w, fused_per_omic))


def _legacy_pw_encoders(dropout: float) -> torch.nn.ModuleDict:
    tokens = {"mRNA": 256, "CNV": 256, "Proteomics": 16}
    unmapped = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
    return torch.nn.ModuleDict(
        {
            n: PathwayBottleneckToTokens(
                spec=PW[n], num_tokens=tokens[n], token_dim=32, dropout=dropout, unmapped_dim=unmapped[n]
            )
            for n in OMICS
        }
    )


def _classifier(in_dim: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(in_dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.4), torch.nn.Linear(128, NUM_CLASSES)
    )


PAIRS = {
    "proposed": (lambda: legacy(), lambda: ProposedModel(PW, **COMMON)),
    "concat": (
        lambda: legacy(use_cross_attention=False, use_gated_fusion=False),
        lambda: ConcatModel(PW, **COMMON),
    ),
    "no_gate": (lambda: legacy(use_gated_fusion=False), lambda: NoGateModel(PW, **COMMON)),
    "fixed_gate_0.5": (lambda: legacy(fixed_gate_value=0.5), lambda: FixedGateModel(PW, **COMMON)),
    "no_residual": (
        lambda: legacy(pathway_unmapped_dim_per_omic={"mRNA": 0, "CNV": 0, "Proteomics": 0}),
        lambda: NoResidualModel(PW, **COMMON),
    ),
    "no_pathway": (lambda: legacy(pathway_use_pathway=False), lambda: NoPathwayModel(PW, **COMMON)),
    "reverse": (
        lambda: legacy(cross_order=("Proteomics", "mRNA", "CNV")),
        lambda: ReverseOrderModel(PW, **COMMON),
    ),
    "all2all": (
        lambda: legacy(cross_edges=list(ALL_DIRECTED_EDGES), multi_edge_fusion="convex_mean"),
        lambda: AllToAllModel(PW, **COMMON),
    ),
    "coattn_bidir": (
        lambda: legacy(
            cross_edges=[("CNV", "mRNA"), ("mRNA", "CNV"), ("mRNA", "Proteomics"), ("Proteomics", "mRNA")],
            fixed_edge_weights=[1.0] * 4,
        ),
        lambda: CoAttnBidirModel(PW, **COMMON),
    ),
    "decoder_primary": (LegacyDecoderPrimary, lambda: DecoderPrimaryModel(PW, **COMMON)),
    "moxgate_joint": (LegacyMoXGATEJoint, lambda: MoXGATEJointModel(PW, **COMMON)),
    "moxgate_pathway": (
        LegacyMoXGATEPathway,
        lambda: MoXGATEPathwayModel(PW, num_classes=NUM_CLASSES, n_heads=8, joint_n_heads=32),
    ),
    "linear_1x128": (
        lambda: TokenOSCARModel(DIMS, NUM_CLASSES, num_tokens=1, token_dim=128, encoder_type="linear", dropout=0.4),
        lambda: LinearOneVectorModel(DIMS, token_dim=128, **COMMON),
    ),
    "linear_1x256": (
        lambda: TokenOSCARModel(DIMS, NUM_CLASSES, num_tokens=1, token_dim=256, encoder_type="linear", dropout=0.4),
        lambda: LinearOneVectorModel(DIMS, token_dim=256, **COMMON),
    ),
    "hallmark_tokens": (
        lambda: legacy(
            num_tokens=50,
            num_tokens_per_omic={"Proteomics": 50},
            encoder_type="pathway_tokens",
            pathway_specs={"mRNA": HALLMARK["mRNA"], "CNV": HALLMARK["CNV"]},
            pathway_proj_per_pathway=8,
        ),
        lambda: HallmarkTokensModel(HALLMARK, DIMS, **COMMON),
    ),
    "vit_chunk_64": (
        lambda: TokenOSCARModel(DIMS, NUM_CLASSES, num_tokens=64, token_dim=32, encoder_type="chunk", dropout=0.4),
        lambda: ViTChunksModel(DIMS, **COMMON),
    ),
}
for _omic, _key in (("mRNA", "mrna_only"), ("CNV", "cnv_only"), ("Proteomics", "rppa_only")):
    PAIRS[_key] = (
        lambda o=_omic: legacy(
            input_dims={o: DIMS[o]},
            use_cross_attention=False,
            use_gated_fusion=False,
            num_tokens_per_omic={"Proteomics": 16} if o == "Proteomics" else None,
            pathway_specs={o: PW[o]},
            pathway_unmapped_dim_per_omic={o: LEGACY["pathway_unmapped_dim_per_omic"][o]},
        ),
        lambda o=_omic: SingleOmicModel(o, PW, **COMMON),
    )


def _build(fn, seed: int = 42):
    torch.manual_seed(seed)
    return fn()


def _batch(seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randn(5, DIMS[n], generator=g) for n in OMICS}


def check_variant(name: str) -> None:
    old_fn, new_fn = PAIRS[name]
    old, new = _build(old_fn), _build(new_fn)

    old_params = [p for p in old.parameters()]
    new_params = [p for p in new.parameters()]
    assert len(old_params) == len(new_params), name
    for a, b in zip(old_params, new_params):
        assert a.shape == b.shape and torch.equal(a, b), name

    batch = _batch()
    for train in (False, True):
        old.train(train)
        new.train(train)
        torch.manual_seed(123)
        out_old = old(batch)
        torch.manual_seed(123)
        out_new = new(batch)
        assert torch.equal(out_old, out_new), f"{name} train={train}"


def test_all_variants_match_legacy() -> None:
    for name in PAIRS:
        check_variant(name)


if __name__ == "__main__":
    failed = []
    for key in PAIRS:
        try:
            check_variant(key)
            print(f"OK   {key}")
        except AssertionError as exc:
            failed.append(key)
            print(f"FAIL {key}: {exc}")
    sys.exit(1 if failed else 0)
