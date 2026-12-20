# Data

The experiments use the public solar data of the Chinese State Grid Renewable Energy Generation Forecasting Competition:

> Y. Chen and J. Xu, "Solar and wind power data from the Chinese State Grid Renewable Energy Generation Forecasting Competition," *Scientific Data*, vol. 9, p. 577, 2022. doi: [10.1038/s41597-022-01696-6](https://doi.org/10.1038/s41597-022-01696-6)

Download the files from figshare: <https://doi.org/10.6084/m9.figshare.17304221.v4>, and place the eight solar station files in this folder under these names:

```
data/
├── Solar station site 1 (Nominal capacity-50MW).xlsx
├── Solar station site 2 (Nominal capacity-130MW).xlsx
├── Solar station site 3 (Nominal capacity-30MW).xlsx
├── Solar station site 4 (Nominal capacity-130MW).xlsx
├── Solar station site 5 (Nominal capacity-110MW).xlsx
├── Solar station site 6 (Nominal capacity-35MW).xlsx
├── Solar station site 7 (Nominal capacity-30MW).xlsx
└── Solar station site 8 (Nominal capacity-30MW).xlsx
```

Each file holds 15-minute records from 2019–2020 (Site 3 ends in July 2019) of the power output in MW and the on-site measurements of total solar irradiance, direct normal irradiance, global horizontal irradiance, air temperature, atmospheric pressure and relative humidity. Air temperature is missing at Site 3 and relative humidity at Sites 1 and 2. The wind farm files of the same dataset are not used.

To keep the data elsewhere, pass `--data-dir <folder>` to any script.
