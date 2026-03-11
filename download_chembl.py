import re 
import chembl_downloader 
import pandas as pd 
import scikit_posthocs as sp 
import seaborn as sns 
import useful_rdkit_utils as uru 
from rdkit import Chem 
from rdkit.Chem.Draw import MolsToGridImage 
from rdkit.Chem.MolStandardize import rdMolStandardize 
from rdkit.rdBase import BlockLogs 
from tqdm.auto import tqdm # Enable progress bars in Pandas tqdm.pandas()
from pathlib import Path


path = chembl_downloader.download_extract_sqlite()
print(path)