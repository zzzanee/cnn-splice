# Expanded splice-site reference panel

The [canonical reference table](../species_references.csv) combines the original animal and plant references with all v002 and v003 candidates. The historical v003 panel carried forward v002 and added 32 species. The new uncompressed FASTA and GFF3 pairs occupy 46.40 GB under the git-ignored `data/` directory. The taxonomic additions use 29.88 GB and the standalone model candidates use 16.52 GB. The canonical table includes exact assemblies, annotation releases where reported, archive URLs, upstream MD5 values and local SHA-256 values from the historical source ledgers. See the [v002 catalog](reference_candidates_v002.md) for the original candidate panel and its reconstruction method.

## Standalone model candidates

These references were selected for species-specific training. The table counts distinct annotated donor and acceptor positions together, before window or motif filtering. Chromosome counts show the number of available units for chromosome-level holdouts. Performance requires a separate training and evaluation run.

| Species | RefSeq assembly | Nuclear chromosomes or linkage groups | Annotated sites | Rationale |
| --- | --- | ---: | ---: | --- |
| *Xenopus laevis* | [GCF_017654675.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_017654675.1/) | 18 | 696,032 | Allotetraploid frog candidate for developmental and genome-duplication comparisons |
| *Homo sapiens* | [GCF_000001405.40](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000001405.40/) | 24 | 559,945 | Human standalone candidate on GRCh38.p14 |
| *Rattus norvegicus* | [GCF_036323735.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_036323735.1/) | 22 | 514,464 | Rodent standalone candidate and direct comparison for the existing mouse |
| *Zea mays* | [GCF_902167145.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_902167145.1/) | 10 | 370,690 | Maize B73 standalone candidate for a large grass genome |
| *Medicago truncatula* | [GCF_003473485.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_003473485.1/) | 8 | 306,870 | Compact legume candidate for plant-specific training |
| *Taeniopygia guttata* | [GCF_048771995.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_048771995.1/) | 41 | 389,099 | Songbird candidate alongside the existing chicken and chickadee |

For *X. laevis*, keep corresponding L and S homeologous chromosomes in the same evaluation partition to limit leakage across the two subgenomes. [Genome study](https://www.nature.com/articles/nature19840)

This command builds 80-base training windows for one reference.

```bash
python scripts/train_multi.py prepare --table species_references.csv \
  --species m_truncatula --prepared-dir data/prepared/reference_v003 \
  --window 40 --seed 42 --hard-negative-fraction 0.5
```

For model training and chromosome holdouts, follow the [CLI guide](cli.md#prepare-once-train-per-species-or-pooled). The canonical table also includes the project’s existing *C. elegans*, fruit fly, zebrafish, mouse and *Arabidopsis* references; the versioned species tables have been removed after preserving their settings in the canonical table. Historical manifests retain their original filenames; use the canonical table with explicit species selection for new reproductions.

## Taxonomic coverage

| Species | RefSeq assembly | Nuclear chromosomes or linkage groups | Annotated sites | Rationale |
| --- | --- | ---: | ---: | --- |
| *Dictyostelium discoideum* | [GCF_000004695.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000004695.1/) | 6 | 33,427 | Social amoeba outside the animal, fungal and plant panels |
| *Phaeodactylum tricornutum* | [GCF_000150955.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000150955.2/) | 33 | 16,012 | Diatom reference for a photosynthetic stramenopile |
| *Saccharomyces cerevisiae* | [GCF_000146045.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000146045.2/) | 16 | 682 | Budding yeast with sparse splice labels for comparison with fission yeast |
| *Crassostrea virginica* | [GCF_053477285.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_053477285.1/) | 10 | 487,075 | Bivalve representative of mollusks |
| *Acropora palmata* | [GCF_964030605.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_964030605.1/) | 14 | 339,717 | Stony coral alongside the sea anemone and hydra |
| *Octopus bimaculoides* | [GCF_001194135.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_001194135.2/) | 30 | 262,959 | Cephalopod comparison for the bivalve |
| *Lepisosteus oculatus* | [GCF_040954835.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_040954835.1/) | 29 | 451,332 | Ray-finned fish outside the teleosts |
| *Petromyzon marinus* | [GCF_010993605.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_010993605.1/) | 85 | 346,206 | Jawless vertebrate |
| *Nematostella vectensis* | [GCF_932526225.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_932526225.1/) | 15 | 330,119 | Sea anemone used in developmental studies |
| *Hydra vulgaris* | [GCF_038396675.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_038396675.1/) | 15 | 289,791 | Hydrozoan comparison for the sea anemone and coral |
| *Branchiostoma floridae* | [GCF_000003815.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000003815.2/) | 19 | 429,932 | Cephalochordate comparison for tunicates and vertebrates |
| *Styela clava* | [GCF_964204865.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_964204865.1/) | 15 | 326,272 | Second tunicate genus alongside Ciona |
| *Daphnia pulex* | [GCF_021134715.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_021134715.1/) | 12 | 246,597 | Close crustacean comparison for Daphnia magna |
| *Bombyx mori* | [GCF_030269925.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_030269925.1/) | 29 | 204,169 | Lepidopteran alongside the fly and honey bee |
| *Parasteatoda tepidariorum* | [GCF_982258835.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_982258835.1/) | 12 | 326,616 | Arachnid alongside insects and crustaceans |
| *Anolis carolinensis* | [GCF_035594765.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_035594765.1/) | 8 | 323,581 | Squamate representative of non-avian reptiles |
| *Ornithorhynchus anatinus* | [GCF_004115215.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_004115215.2/) | 31 | 389,264 | Monotreme comparison for therian mammals |
| *Adiantum capillus-veneris* | [GCF_014529385.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_014529385.1/) | 30 | 327,140 | Fern between the bryophyte and seed plant comparisons |
| *Amborella trichopoda* | [GCF_054954075.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_054954075.1/) | 13 | 231,569 | Early-diverging flowering plant for comparison with the grasses and eudicots |
| *Vitis vinifera* | [GCF_030704535.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_030704535.1/) | 19 | 264,405 | Eudicot outside the Arabidopsis lineage |
| *Brachypodium distachyon* | [GCF_000005505.3](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000005505.3/) | 5 | 270,218 | Compact model grass alongside rice and maize |
| *Ostreococcus tauri* | [GCF_000214015.3](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000214015.3/) | 20 | 4,090 | Small marine green alga alongside Chlamydomonas |
| *Cyanidioschyzon merolae* | [GCF_000091205.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000091205.1/) | 20 | 113 | Red alga for an algal comparison outside green plants |
| *Halichondria panicea* | [GCF_963675165.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_963675165.1/) | 17 | 306,226 | Demosponge to sample an animal lineage outside Bilateria |
| *Apostichopus japonicus* | [GCF_037975245.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_037975245.1/) | 23 | 416,935 | Sea cucumber comparison for the existing sea urchin |
| *Scyliorhinus canicula* | [GCF_902713615.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_902713615.2/) | 31 | 417,820 | Cartilaginous fish for comparison with jawless and bony fish |

## Local provenance

Each pair keeps primary-assembly nuclear chromosomes or linkage groups and their matching GFF3 features in upstream coordinates. Each directory includes a `reference_source.json` with retained record lengths and checksums. The project preflight checked feature bounds, exon-parent types and strands, and scanner anchor orientation. See the [reconstruction instructions](reference_candidates_v002.md#local-files-and-provenance) to retrieve the pinned archives.
