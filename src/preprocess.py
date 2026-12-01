"""Apply the original authors' exclusions and corrections without changing raw CSVs."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'


def study_data(study):
    """Read one study and apply its documented corrections."""
    d = pd.read_csv(DATA / f'Study{study}_Data.csv')
    if study == 2:  # Repeat participant: Study 2 Analyses.R excludes chain 119.
        d = d.loc[d['chain'] != 119].copy()
    if study == 3:  # Age typo corrected in Study 3 Demographics Table.R.
        d.loc[pd.to_numeric(d['Age.Screener'], errors='coerce') == 300, 'Age.Screener'] = 30
    return d.reset_index(drop=True)
