# Research alignment with Prof. Koji Kamagata’s group

The connection is a shared evaluation problem: a model can improve a summary score while altering an anatomical boundary or a downstream measurement. This project tests that problem in whole-liver segmentation on CT. The Juntendo studies address different questions in MRI, with different inputs, reference standards and outcomes.

## Structure-preserving enhancement of synthetic FLAIR

Kamio and colleagues used a 3D U-Net-based attention network to estimate voxelwise weights from five 3D-QALAS source images, with conventional 3D FLAIR as the reference. Their losses included pixel fidelity, content and style terms. The output is an enhanced intensity image. The liver project produces a binary mask using a slice-wise 2D model and evaluates overlap, surface distance and anatomical errors. The transferable approach is to assess anatomical fidelity separately from the optimization objective, using paired references, multiplanar review and case-level error analysis. A FLAIR study would also need to test lesion conspicuity and preservation of small structures. [Kamio et al., Magnetic Resonance in Medical Sciences](https://doi.org/10.2463/mrms.mp.2026-0101)

## Diffusion MRI batch-effect mitigation

Wada and colleagues addressed scanner- and protocol-related shifts in diffusion MRI using a learned transformation. The current liver baseline uses a fixed case-level split from a single public dataset and has no measured cross-site performance. A related future experiment would prespecify site- or scanner-held-out evaluation, then measure both the reduction in acquisition-related variation and the preservation of relevant biological variation. Case-level Dice, boundary distance and volume agreement would assess segmentation; diffusion MRI harmonization would require metrics tied to its quantitative maps and downstream associations. [Wada et al., Journal of Magnetic Resonance Imaging](https://doi.org/10.1002/jmri.29088)

## Noninvasive MRI measures of glymphatic system activity

The group has studied indices such as DTI-ALPS, perivascular-space volume fraction and extracellular free water as indirect measures, and has investigated relationships with amyloid deposition and cognition. The connection is measurement reliability. A spatial or preprocessing error can propagate into an ROI-derived quantity even when an image or mask appears visually plausible. In a future MRI project I would document ROI placement and sensitivity to preprocessing, evaluate reproducibility across protocols, and distinguish reliability from biological interpretation. [Kamagata et al., Neurology](https://doi.org/10.1212/WNL.0000000000201300) · [Juntendo Medical Journal proceedings](https://doi.org/10.14789/ejmj.JMJ26-0012-S)

## Discussion question

How would we design a paired and scanner-held-out evaluation to test whether image enhancement improves readability while preserving small-lesion conspicuity and the quantitative measurements used downstream?
