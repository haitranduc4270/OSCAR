# Omics vs label EDA (PCA scatter)

Full cohort = fold_1 train+val. Features z-scored before PCA.

- Overview: `material/eda_omics_vs_label/overview_silhouette.png`

## BRCA (N=511)
- Counts: {'LumA': 248, 'LumB': 98, 'Basal': 112, 'HER2': 53}
- Per-omic PCA: `material/eda_omics_vs_label/brca_pca_per_omic.png`
- Concat + cross-omic PC1: `material/eda_omics_vs_label/brca_pca_concat_cross.png`
- Concat silhouette (PC1–10): **0.116**; PC1 corr mRNA–CNV=-0.644, mRNA–Proteomics=-0.013

## LUNG (N=682)
- Counts: {'LUAD': 359, 'LUSC': 323}
- Per-omic PCA: `material/eda_omics_vs_label/lung_pca_per_omic.png`
- Concat + cross-omic PC1: `material/eda_omics_vs_label/lung_pca_concat_cross.png`
- Concat silhouette (PC1–10): **0.187**; PC1 corr mRNA–CNV=-0.301, mRNA–Proteomics=0.033

## COADREAD (N=222)
- Counts: {'CMS2': 86, 'CMS4': 69, 'CMS3': 34, 'CMS1': 33}
- Per-omic PCA: `material/eda_omics_vs_label/coadread_pca_per_omic.png`
- Concat + cross-omic PC1: `material/eda_omics_vs_label/coadread_pca_concat_cross.png`
- Concat silhouette (PC1–10): **0.116**; PC1 corr mRNA–CNV=-0.086, mRNA–Proteomics=0.088
