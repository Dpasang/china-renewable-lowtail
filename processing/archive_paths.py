"""Portable input roots; no network access or credentials are needed to import this module."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
def archive_path(kind,suffix=''):
    defaults={'analysis':ROOT,'climate':ROOT/'external'/'ISIMIP3b_bias-adjusted','cmfd':ROOT/'external'/'CMFD_daily'}
    env={'analysis':'ISIMIP_ANALYSIS_BASE','climate':'ISIMIP_CLIMATE_ROOT','cmfd':'CMFD_DAILY_ROOT'}
    return str(Path(os.environ.get(env[kind],str(defaults[kind])))/suffix)
