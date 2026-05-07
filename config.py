import matplotlib as mpl

COLORS = {
    "logistic_sgd":           "#D94F3D",
    "random_forest_small":    "#E1AF00",
    "random_forest_medium":   "#C49200",
    "random_forest_large":    "#8A6600",
    "logistic_lbfgs":         "#B4101F",
    "one_layer_small":  "#4FADA8",   
    "one_layer_medium": "#2A7A74",   
    "one_layer_large":  "#0D4040",  
}

def set_plot_style():
    mpl.rc('font', family='serif') 
    mpl.rcParams.update({
        "axes.labelsize":  10,
        "axes.titlesize":  12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 8,
    })