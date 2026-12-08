# Baseline 001 final held-out evaluation

The locked epoch-40 checkpoint achieved a mean whole-liver Dice of **0.9188** on all 20 internally held-out cases (case-bootstrap 95% CI 0.8631–0.9502). The 19-case validation mean used for model selection was 0.9335. Training completed 40 epochs. The partial 41st epoch was excluded.

Mean test IoU was 0.8640, precision 0.9437, recall 0.9142 and HD95 20.55 mm. The checkpoint, inference procedure and case-level partitions were locked before test voxel access. Future confirmatory studies require new untouched data.

Dice ranged from 0.4417 to 0.9676. Recall in the lowest-Dice case was 0.2856 and predicted volume was 70.7% below reference. All 20 observations contributed to the result.

This release includes two English PDFs, the protocol and model fingerprint, aggregated test statistics, the learning history and non-imaging figures. Case-level masks and CT-derived illustrations are archived locally. Earlier material remains accessible in Git history.

[Trilingual results](https://qwwshr968-bot.github.io/Medical-Imaging-AI-Lab/) · [MSD dataset and attribution](https://registry.opendata.aws/msd/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
