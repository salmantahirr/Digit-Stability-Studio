# Can a handwritten digit survive a one-pixel shift?

A digit reader scores well on centered images. Would its decision survive a small alignment change at the edge of a scanner?

## Reproduce

Use Python 3.12 and python -m pip install -r requirements.txt.  Open dashboard.html locally alongside analysis.png. Lab.ipynb includes executed cells, a chart and interpretation.

Run from the project directory with assertions enabled.

`python study.py`

## Design

Use the 1,797 handwritten samples in the scikit-learn digits collection. Each image has 64 pixel values from zero to sixteen. Derive total intensity and the sum inside the central four by four area. Keep 450 stratified images for evaluation with seed 91. Train nearest neighbour models with one and five neighbours on the original flattened pixel vectors. Exclude label and derived summaries.

Shift each test image right by one column with zeros entering on the left. The last column is lost. Evaluate both models on identical rows before and after this perturbation.

## Evidence

The ten digit groups contain between 174 and 183 samples. Mean central intensity ranges from about 102 for two to 171 for four. Total and central intensity correlate at 0.4893. One neighbour gets 444 of 450 original images correct and 270 shifted. Five neighbours get 440 and 274. Increasing the neighbourhood alone recovers only four shifted decisions. See results.txt for captured output.

## Limits and next step

Test alignment correction and translated training examples on a fresh split. Cropping and movement occur together in this experiment. A padded control would separate those effects before a scanner pilot.

[Reference](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

![Analysis](analysis.png)