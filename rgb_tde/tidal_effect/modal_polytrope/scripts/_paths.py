"""Folders used by all scripts; importing this also puts the package on sys.path."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')       # inputs shipped with the code
WORK = os.path.join(ROOT, 'work')       # run outputs (pickles, json)
OUT = os.path.join(ROOT, 'figures')     # figures
for d in (WORK, OUT):
    os.makedirs(d, exist_ok=True)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
BASIS = os.path.join(WORK, 'basis_poly15.pkl')
BASIS_BIG = os.path.join(WORK, 'basis_poly15_big.pkl')
SPH = os.path.join(DATA, 'sph_fig2_curves.json')
CUBIC = os.path.join(DATA, 'cubic_model_curves.json')
