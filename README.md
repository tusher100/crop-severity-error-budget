# An error budget for image-based crop disease severity in wheat and maize

Code for the paper *Beyond model accuracy: an error budget for image-based crop disease severity in wheat and maize*
(Tusher, Rahman, Abdul Karim, Mansor, Al Farid; submitted).

The code splits the error of plot-level disease severity into three parts: the network, the few leaves that were photographed, and the change of the disease after the photo. It also tests how many plots must be visited again to update old estimates.

## Data (not included, download from the owners)

| Data | Source | Licence |
|---|---|---|
| Wheat leaf image sequences (Anderegg and McDonald) | https://doi.org/10.3929/ethz-b-000739194 | CC BY 4.0 |
| Maize scores and network predictions (Hammett et al.) | https://github.com/GageLab/uav4slb, commit `6a03b57` | see that repository |
| Maize drone images | https://doi.org/10.5061/dryad.tht76hffg, https://doi.org/10.15482/USDA.ADC/34890802 | CC0 |
| Fungicide trials (Holst and Donner; Holst) | https://doi.org/10.5281/zenodo.6390211, https://doi.org/10.5281/zenodo.6521175 | CC BY 4.0 |

The wheat and yield-trial scripts download what they need. If a download link inside a script has changed, use the DOI above.

## Install

```
pip install -r requirements.txt
```

Scripts 03, 10 and 12 train networks and need a GPU. They were run on Kaggle (NVIDIA T4). All others run on a CPU.

## Run: maize

```
git clone https://github.com/GageLab/uav4slb
git -C uav4slb checkout 6a03b57
python maize/accuracy_and_figures.py uav4slb
python maize/split_shared_change.py uav4slb
python maize/error_budget_intervals.py uav4slb
python maize/revisit_test.py uav4slb
python maize/scoring_groups.py uav4slb
python maize/two_field_days.py uav4slb
```

The expected output is in `results/`.

## Run: wheat and yield trials

The files are Kaggle notebooks saved as Python scripts. Two environment variables set the folders: `P6_OUT` (output) and `P6_IN` (searched for outputs of earlier scripts). Without them the Kaggle folders are used. `P6_FAKE*` variables were used only for quick tests with synthetic data.

```
mkdir -p out
export P6_OUT=$PWD/out P6_IN=$PWD/out
python wheat/03_photo_network.py        # first: writes p6_photo_predictions.csv
python wheat/08_error_budget.py
python wheat/09_shared_change.py
python wheat/10_networks_and_revisit.py # writes p6_all_networks.csv
python wheat/11_treatments.py
python wheat/12_comparison_ablation_figures.py # writes p6_methods.csv, abl_full.npz
python wheat/14_matched_days_and_forecasts.py
```

## Which script makes what

| Paper | Script |
|---|---|
| Tables 3 to 5, Fig. 9, photos in Figs. 2 and 4 | `wheat/12_comparison_ablation_figures.py` (networks from `03` and `10`) |
| Figs. 7, 8 and 11 | `figures/fig7_8_11.py` (numbers printed by `wheat/14`, in `results/wheat_figure_numbers.txt`) |
| Same-day error on the 618 plot-days (Table 7), value of one photo, wheat forecasts (Table 10) | `wheat/14_matched_days_and_forecasts.py` |
| Table 8, maize forecasts (Table 10) | `maize/two_field_days.py` |
| Table 6, Figs. 3 and 10 | `maize/accuracy_and_figures.py` |
| Table 7, wheat part of Table 10 | `wheat/10_networks_and_revisit.py` |
| Wheat error budget | `wheat/08_error_budget.py`, `wheat/09_shared_change.py`, `wheat/11_treatments.py` |
| Second photo of the same or another leaf | `wheat/02_stress_tests.py` |
| Table 9, maize error budget | `maize/revisit_test.py`, `maize/split_shared_change.py`, `maize/error_budget_intervals.py` |
| Maize part of Table 10 | `maize/revisit_test.py` |
| Change between scoring groups | `maize/scoring_groups.py` |
| Spray rule | `wheat/01` to `wheat/05` |
| Yield trials | `yield_trials/06_corteva_trials.py`, `yield_trials/07_basf_trials_and_pooled.py` |
| Figs. 12 and 13 | `figures/fig12_fig13.py` (values typed in from the outputs above) |
| Maize photos in Fig. 2 | `figures/13_maize_example_photos.py` |

The diagrams (Figs. 1, 5 and 6) were drawn in LaTeX and are not part of this code.

## Notes

- In script 08, the seven-day values mix two sets of plot-days. The paper uses the seven-day values of script 09.
- The spray rule did not pass its preset target. The scripts are included so that the negative result can be checked.
- The code was written with the help of Claude (Anthropic).

## Citation

See `CITATION.cff`. The code is under the MIT licence; the data keep their own licences.
