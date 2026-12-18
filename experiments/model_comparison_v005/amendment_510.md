# Resource/user amendment — before 510-base training or final assessment

2026-12-17 ~16:05Z. User explicitly authorized trying SpliceBERT's expected 510-base
input if it improves accuracy. This is an additional context trial, not a silent
replacement of the required common320 result. No continuous metrics have been
inspected to choose this amendment; no final assessment has run.

- Same published immutable checkpoint/tokenizer, frozen backbone/head training,
  seed42, six epochs, Adam.001, batch128 head, microbatch8 frozen encoding.
- Extract actual radius255 FASTA contexts at the existing train/validation anchors.
  Record unsupported anchors and extension hashes BEFORE this fit. Anchor at base255,
  token256 after CLS; exactly510 bases plus CLS/SEP,512 tokens. No padding/truncation.
- Retain320 and510 fits separately. Complete-reference full-context panels and
  thresholds/ranking rules are UNCHANGED. Coverage510 requires its actual longer
  context; report coverage differences and shared positions, not speed gains from
  fewer anchors. Supplemental cropped timings restrict320 comparators to common
  radius255 eligibility where feasible.

Measured portable BERT320 saved inference takes about1.016 seconds per128 MPS
windows after warmup; 200k windows per full validation/assessment pass therefore
cost about26minutes each. The510 model is expected to cost more. To preserve the
four-hour deadline, final assessment allocation is changed **before selection and
before any final assessment outcomes**: freeze every completed checkpoint/policy,
but evaluate only the fresh residual42 baseline and the strongest gate-eligible
seed42 candidate (plus cheap non-BERT descriptive candidates if time remains).
Nonfinalists remain completed real-data screens with validation evidence, NOT
finalists evaluated. Seed42 stays the representative; repeats do not choose seeds.
This replaces the original all-completed-candidate final-pass allocation, not the
quality ranking or safety gates. No defaults/bundles are promoted automatically.

Prioritize unchanged full validation panels and10kb MPS timings over additional
fits. Repeat baseline and selected candidate seeds73/101 when measured time permits;
a high-cost BERT repeat may be incomplete rather than displace core verification.
CPU BERT timings receive bounded attempts: complete1kb requests first, attempt10kb
only with sufficient remaining allocation; preserve incomplete requests, no invented
medians. A measured MPS/CPU export failure was found in the first320 trace (CPU mask
constant); old bytes retained in artifact_cpu_only_v1 and repaired by explicit
like-created masks, no training changes. CPU/MPS batches1/2/7 parity verified.
No fine-tuning, dense attention, longer-context non-BERT runs or website work.
