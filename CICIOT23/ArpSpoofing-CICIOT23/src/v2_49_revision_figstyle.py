"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Plot style for the revision figures.
"""
import matplotlib as mpl
mpl.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix',
 'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
 'axes.linewidth':0.6,'lines.linewidth':1.1,'savefig.bbox':'tight','savefig.pad_inches':0.02,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False})
MC={"LightGBM":"#D55E00","XGBoost":"#009E73","CatBoost":"#CC79A7","RandomForest":"#0072B2"}
MS={"LightGBM":"-","XGBoost":"--","CatBoost":"-.","RandomForest":":"}
NAME={"LightGBM":"LightGBM","XGBoost":"XGBoost","CatBoost":"CatBoost","RandomForest":"Random Forest"}
