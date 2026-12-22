# <img src="figures/pastl_logo.png" alt="PASTL logo" height="100"><br>PASTL: Protein Abundance prediction from Sequence via Transfer Learning

PASTL finetunes the pretrained genomic model [Enformer](https://www.nature.com/articles/s41592-021-01252-x)
with a biologically gated spatial attention head to predict relative protein levels in
normal-adjacent lung tissue from genomic sequence. Sequence-to-function models learn
functional genomics readouts of chromatin and transcription, which explain only part of
protein variation. PASTL asks whether changing the molecular phenotype used for supervision
redirects a pretrained genomic model towards a different layer of regulation.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

> **Manuscript in preparation.** Chernenkoff, S., Kemogne Kamdoum, A. G., Wang, D., Chen, Y.,
> Weeraman, J. & Long, Q. *Transfer learning reveals post-transcriptional sequence determinants
> of protein level* (2026).

## Summary

- PASTL predicts held-out protein levels from sequence alone and captures regulatory signal
  absent from pretrained Enformer embeddings, with its largest advantage where mRNA is
  poorly correlated with protein.
- At matched distance from the transcription start site (TSS), its attention favours coding
  sequence and the 3′UTR over promoter-like elements.
- Relative to Enformer, PASTL keeps its mutational sensitivity at the TSS and is 2.3-fold
  more sensitive in the 3′UTR, at RNA-binding protein (RBP) motifs, microRNA target sites
  and polyadenylation signals.
- Used as a variant prior for a lung adenocarcinoma (LUAD) proteome-wide association study
  (PWAS), PASTL detects associations missed by Enformer-prioritized variants, including
  *CTSH*, where patient RNA-seq supports a post-transcriptional mechanism.

> **Note on data.** This repository contains code and lightweight reference files only. The
> proteomics and RNA-seq data (CPTAC), germline genotypes, reference genome, GTEx and GENCODE
> annotations, and GWAS and QTL summary statistics are **not** included.
> Several are large or under controlled access. Every input and output location is passed as
> a command-line argument, so the pipeline can be pointed at local data directories.

## Method overview

<img src="figures/architecture.png" alt="PASTL architecture" width="260"><br>
<em><b>PASTL finetunes Enformer with a biologically gated spatial attention head to predict a
single protein value per gene.</b> A 196,608 bp window centred on the CAGE-refined TSS passes
through the Enformer trunk, whose transformer blocks and final pointwise convolution are
finetuned. The 896 bin × 3,072 channel embeddings pass through a pointwise feature bottleneck
(3,072 → 256). An attention MLP scores every bin, and a gene-locus mask restricts the softmax
to the bins spanning the target transcript. The attention-weighted sum feeds a linear head
that predicts cohort-mean relative protein level.</em>

- **Why this design.** Each component addresses a constraint of learning from one protein
  value per gene. The bottleneck, with strong dropout (0.6) and gradient clipping, limits the
  effective number of parameters against ~8,400 training genes. The attention head decides how
  much weight each bin receives, and the gene-locus mask keeps it on the target transcript
  rather than neighbouring genes or intergenic sequence. The convolutional tower that
  recognizes local motifs stays frozen, so PASTL learns how motifs contribute to protein level
  without relearning the motifs themselves.
- **Target.** The cohort-mean log2 TMT ratio of each protein across 214 CPTAC-3 LUAD
  normal-adjacent tissue samples, standardized with training-gene statistics. Each value is a
  ratio to a shared reference pool, so the target is relative, not absolute, abundance.
- **Splits.** Genes inherit Enformer's published train/validation/test intervals (8,429 / 745 /
  926 genes). Genes whose output region spans intervals from two splits are removed.
- **Training.** AdamW (weight decay 0.01, effective batch 64). The head trains alone for 10
  epochs, then the transformer blocks and final convolution are unfrozen, with learning rates
  of 1.5 × 10⁻⁵ (head) and 10⁻⁶ (trunk), 5-epoch warmup and cosine decay, for 50 epochs.
- **Comparators.** The *Enformer Elastic Net* fits an elastic net to pretrained Enformer
  embeddings mean-pooled over the gene-locus mask. The *Central Bin Linear* model maps the TSS
  bin embedding to the target with one linear layer, trained like PASTL.

## Results

### PASTL predicts protein levels from sequence alone

<img src="figures/accuracy.png" alt="Prediction accuracy" width="360"><br>
<em><b>PASTL predicts held-out protein levels from genomic sequence alone.</b> Observed versus
predicted protein targets on the held-out test set (n = 926 genes) for PASTL (r = 0.44),
the Enformer Elastic Net (r = 0.42) and the Central Bin Linear (r = 0.41).
Grey lines are least-squares fits. PASTL was the most accurate, but the differences were not
significant (P ≥ 0.16, BH-adjusted).</em>

### PASTL's advantage concentrates where protein level is less proportional to mRNA

<img src="figures/rna_protein_trend.png" alt="Accuracy against RNA-protein R²" width="340"><br>
<em><b>PASTL outperforms the Enformer Elastic Net where RNA-protein concordance is low to
moderate.</b> Top: model errors relative to predicting the mean (SE<sub>norm</sub>), as LOWESS
fits with bootstrap 95% bands for each model, against the per-gene RNA-protein R² percentile. Bottom: the
paired contrast ΔSE<sub>norm</sub> (positive means PASTL is better). HC3 trend P = 0.011,
adjusted for target magnitude.</em>

### Protein supervision captures signal absent from the pretrained Enformer embeddings

After conditioning on the Enformer Elastic Net predictions, PASTL predictions keep a partial
correlation of r = 0.17 with the target (95% CI 0.10-0.24), while the Enformer Elastic Net keeps
only r = 0.07 after conditioning on PASTL (95% CI −0.01 to 0.14). PASTL predictions also
correlate with protein level (r = 0.44) but not with mRNA level (r = −0.03), so PASTL captures
protein-level information that is not inferred from mRNA abundance.

### At matched distances, PASTL attention favours coding sequence and the 3′UTR over promoter-like elements

<img src="figures/attention_features.png" alt="Attention preference by genomic feature" width="400"><br>
<em><b>Attention prefers sequence retained in mature mRNA, and genes fall into three attention
modes.</b> Top: attention preference by feature, as Cohen's d of log attention for feature
versus non-feature bins within ~1 kb strata of distance to the TSS (n = 9,204 genes). Median d:
CDS +0.75, 3′UTR +0.19, ELS +0.09, intron −0.56, 5′UTR −0.92, CTCF −0.94, PLS −1.31. Bottom:
each row is one gene's distance-matched d, clustered into CDS-focused, 3′UTR-focused and
promoter/5′UTR-avoiding modes. GENCODE features: CDS, intron, 5′UTR, 3′UTR. ENCODE cCREs:
PLS (promoter-like), ELS (enhancer-like), CTCF-bound.</em>

<img src="figures/attention_examples.png" alt="Attention examples per mode" width="360"><br>
<em><b>One representative gene per attention mode.</b> <i>COL1A2</i> (CDS-focused), <i>ELN</i>
(3′UTR-focused) and <i>EEF1B2</i> (promoter/5′UTR-avoiding). Grey bars show attention as a
percentage of the total over the 115 kb output window; the lane below shows annotated
features.</em>

### PASTL gains sensitivity to 3′UTR regulatory motifs while keeping Enformer's sensitivity at the TSS

Every single-nucleotide substitution in the TSS ± 2 kb window, 5′UTR, CDS and 3′UTR of 150
test genes was scored by in silico saturation mutagenesis (ISM) with PASTL and base Enformer.
Each model's effects are scaled by the SD of its reference predictions, so the two models can
be compared directly.

<img src="figures/ism_regions.png" alt="ISM sensitivity by region" width="360"><br>
<em><b>PASTL keeps Enformer's sensitivity at the TSS and gains in the CDS and 3′UTR.</b>
Per-gene mean effect per substitution, PASTL against Enformer, by region (grey points are
genes from the other regions; BH-adjusted paired Wilcoxon P). PASTL's effect is 1.6-fold
larger in the CDS (72% of genes) and 2.3-fold larger in the 3′UTR (90% of genes), and
Enformer is more sensitive in the 5′UTR.</em>

<img src="figures/ism_motifs.png" alt="ISM sensitivity at regulatory motifs" width="360"><br>
<em><b>The gain extends to post-transcriptional regulatory motifs in the 3′UTR.</b> As above,
for 3′UTR bases in RNA-binding protein (RBP) motifs (ATtRACT), predicted miRNA target sites
(TargetScan) and polyadenylation signals (PAS). PASTL's effect is 2.1- to 2.4-fold larger and
exceeds Enformer's in 79-89% of genes.</em>

<img src="figures/ism_lypd3.png" alt="LYPD3 3′UTR ISM" width="900"><br>
<img src="figures/ism_celf1.png" alt="CELF1 3′UTR ISM" width="900"><br>
<em><b>PASTL's sensitivity concentrates at 3′UTR regulatory sites where Enformer's effects are
minimal.</b> 3′UTR windows of <i>LYPD3</i> and <i>CELF1</i>, 5′→3′ on the transcript strand.
Top: reference sequence, with letter height equal to the mean PASTL effect at each base, and
boxes at selected motif sites. Middle: effect of each substitution for PASTL and Enformer,
coloured by the substituted base. Bottom: RBP, miRNA and PAS sites at PASTL-dominant
positions. In <i>LYPD3</i>, every base of a miR-28-5p/miR-708-5p target site and an HNRNPA1
motif is PASTL-dominant.</em>

On fine-mapped GTEx v10 lung QTLs, PASTL keeps the transcriptional sensitivity learned during
pretraining (zero-shot AUROC 0.767 vs 0.745 for Enformer on eQTLs, 0.702 vs 0.707 on sQTLs).

### PASTL variant scores act as an additive functional prior for proteome-wide association

LUAD GWAS variants (McKay et al. 2017; 2.8 million after deduplication) were ranked by each
model's distance-corrected effect, and the top 250K, 500K and 1M variants were used to train
per-gene protein imputation models for a proteome-wide association study (PWAS). 29-37% of
PASTL's top-ranked variants fall in the gene body of the target transcript, compared with
21-31% for Enformer.

<img src="figures/pwas_circos.png" alt="PWAS circos" width="520"><br>
<em><b>Genome-wide view of the PWAS under each prioritization.</b> From outside to inside, the
250K, 500K and 1M sets, showing −log10 P of each tested gene under PASTL (teal) and Enformer
(red) prioritization. Dashed lines are each ring's FDR threshold, the red marks on the inner
ring are the GWAS loci, and significant genes are labelled.</em>

<img src="figures/pwas_hits.png" alt="PWAS hits" width="480"><br>
<em><b>PWAS on PASTL-prioritized variants detects four protein-level associations that the
other variant sets miss.</b> Genes significant (FDR q &lt; 0.05) under at least one condition.
Dot area scales with −log10 q for the PWAS on all variants (grey) and on each prioritized set
(teal, PASTL; red, Enformer). <i>CTSH</i>, <i>IL18</i>, <i>MAPT</i> and <i>NUDT5</i> are
significant only under PASTL prioritization. Annotation rows mark genes whose TSS is within
500 kb of a GWAS locus, lung cancer genes in the GWAS Catalog, DrugBank targets, and the
median cross-validated R² of each gene's imputation model.</em>

<img src="figures/variant_overlap.png" alt="Overlap of prioritized significant variants" width="480"><br>
<em><b>The two models prioritize complementary GWAS variants.</b> Genome-wide significant
variants (976 with P &lt; 5 × 10⁻⁸) in each prioritized set: only PASTL (teal), both models,
and only Enformer (red).</em>

### PASTL reveals a post-transcriptional mechanism at the *CTSH* locus

<img src="figures/ctsh_mechanism.png" alt="CTSH mechanism" width="900"><br>
<em><b>Proposed mechanism linking the splice-region variant rs12148472 to LUAD risk.</b> The
variant sits at position +4 of the <i>CTSH</i> intron 2 splice donor and carries 72% of the
250K PWAS z. Its C allele raises inclusion of an exon that targets <i>CTSH</i> transcripts for
nonsense-mediated decay (NMD), lowering mature mRNA and protein. Edges are coloured by type of
evidence, and dashed edges need experimental confirmation. The association is independent of
the nearby 15q25 <i>CHRNA5</i> GWAS signal.</em>

<img src="figures/ctsh_ism.png" alt="CTSH window ISM" width="480"><br>
<em><b>PASTL's most sensitive bases in the <i>CTSH</i> input window sit at the variant.</b>
ISM across the 196,608 bp window as the maximum effect per 500 bp, in SDs of each model's
reference predictions (PASTL up, Enformer down),
below the <i>CTSH</i> exons and the PASTL 250K imputation weights (size and shade show the
share of the PWAS z; the star is rs12148472). Bottom: every PASTL substitution in a 55 bp
window around the variant, coloured by the substituted base. PASTL ranks rs12148472
2,088th of 2.8 million GWAS variants.</em>

<img src="figures/ctsh_splicing.png" alt="CTSH splicing by genotype" width="700"><br>
<em><b>Patient RNA-seq supports the mechanism.</b> Left: CPTAC normal-adjacent lung RNA-seq by
genotype, with mean coverage over exon 2, the NMD exon and exon 3 (5′→3′) and arcs for mean
junction reads per patient. Below are the two isoforms, with the premature stop codon
outlined. Right: NMD exon inclusion per patient (logit regression on dosage, BH-adjusted).</em>

<img src="figures/ctsh_levels.png" alt="CTSH per-allele effects" width="400"><br>
<em><b>Most of the mature mRNA reduction is post-transcriptional.</b> Exon-intron split
analysis: log2 change per C allele (95% CI) in pre-mRNA (intronic reads), mature mRNA
(exonic reads) and protein (log2 TMT ratio). Mature mRNA falls by 0.87 log2 units and
pre-mRNA by 0.38; the bracket shows their difference (−0.49, BH-adjusted P).</em>

## Repository layout

| Path | Contents |
| --- | --- |
| `model/` | PASTL model, dataset, config, training, evaluation and tests |
| `model/configs/` | Example finetuning config |
| `preprocessing/` | Builds `sequences_protein.bed` (TSS, gene-locus mask, split and target per gene) |
| `analysis/` | Predictions and every analysis in the manuscript, with its figure panels |
| `data/` | Lightweight reference files (`sequences_protein.bed`, Enformer intervals and targets) |
| `figures/` | Key figure panels shown in this README |
| `palette.py`, `pastl.mplstyle` | Shared plotting style (5 pt text, model colours) |

## Usage

Every script uses `argparse`. Run any script with `-h` to see its inputs, outputs and an
example command. Paths default to repository-relative locations (e.g. `out/predictions`)
and can be overridden on the command line. Scripts that score many genes or variants
(`run_ism.py`, `run_window_ism.py`, `predict_variants.py`, `train_imputation_models.py`)
can be split across a SLURM array, as shown in their docstrings.

```bash
# 1. Inputs and training
python preprocessing/build_sequences_bed.py --config model/configs/config.yaml \
    --gtf /path/to/gencode.v36.annotation.gtf.gz \
    --gtex /path/to/GTEx_Analysis_v8_Transcript_Median_TPM.txt.gz \
    --cage /path/to/hg38_CAGE_peaks.bed.gz
python model/precache_sequences.py --config model/configs/config.yaml
python model/train.py --config model/configs/config.yaml

# 2. Predictions on the held-out genes, and pretrained Enformer embeddings for the comparator
python analysis/predict.py --config model/configs/config.yaml --mode pastl \
    --wandb_run_id <run_id> --checkpoint_name best.pt \
    --checkpoints_dir out/model/checkpoints --predictions_dir out/predictions
python analysis/predict.py --config model/configs/config.yaml --mode enformer \
    --predictions_dir out/predictions

# 3. Analyses and figures, one section at a time
python analysis/performance/performance.py -h
```

## Model weights

The trained PASTL weights are available on Zenodo
([10.5281/zenodo.25533278](https://doi.org/10.5281/zenodo.25533278)). To use them, save
`pastl_weights.pt` under `out/model/checkpoints/pastl/` and pass the folder and file names to
any script that loads a checkpoint:

```bash
python analysis/predict.py --config model/configs/config.yaml --mode pastl \
    --wandb_run_id pastl --checkpoint_name pastl_weights.pt \
    --checkpoints_dir out/model/checkpoints --predictions_dir out/predictions
```

## Dependencies

See `requirements.txt`. Core stack: PyTorch, `enformer-pytorch`, NumPy, pandas,
scikit-learn, statsmodels and matplotlib.

## License

Code is released under the [MIT License](LICENSE). The model weights are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and were finetuned from
[EleutherAI/enformer-official-rough](https://huggingface.co/EleutherAI/enformer-official-rough).
