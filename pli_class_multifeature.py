import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import numpy as np

from argparse import ArgumentParser

import yaml

#Object to read in arguments passed when running this file from a shell script
parser = ArgumentParser()

#Argument for the parquet file to read from
parser.add_argument("--input_file", "--parquet_file", dest="parquet_file")

#Argument for the output plot path
parser.add_argument("--plot_stem", dest="plot_stem")

#Argument for the run name to put in the plot title
parser.add_argument("--run_name", dest="run_name", default="")

#Argument for the string containing the MAE value
parser.add_argument("--accuracy_string", dest="accuracy_string", default="")

#Argument for the outplot log path
parser.add_argument("--log_file", dest="log_file")

#Argument for the name of the config file used
parser.add_argument("--config_file", dest="config_file", default="")

#Argument for the hyperparameter being changed
parser.add_argument("--hyperparameter_name", dest="hyperparameter_name", default="")

#Argument for the hyperparameter value being used
parser.add_argument("--hyperparameter_value", dest="hyperparameter_value", default="")

#Argument for the training time
parser.add_argument("--training_time", dest="training_time", default="")

#Argument for the number of epochs
parser.add_argument("--num_epochs", dest="num_epochs", default="")

#Read arguments and store them in 
script_arguments = parser.parse_args()

#Path and filename of parquet file to read data from
###parquet_file = r"C:\Users\kmcc3\projects\MPhys\HepSetRegCode\ttbar-2L-inference_271026.parquet"

#Modified load_config function from config.py in HepSetReg
def load_config(config_path,stage):
    with open(config_path) as f:
        full_config = yaml.safe_load(f)

    config = full_config[stage]
    # anything outside train:/predict: (feature/branch names, aim_repo, ...)
    # is shared by both stages, so merge it into whichever one was asked for.
    for key, value in full_config.items():
        if key not in ("train", "predict"):
            config[key] = value

    return config

#Pandas dataframe containing true values for target features and their associated predictions
inference_dataframe = pd.read_parquet(script_arguments.parquet_file)

config = load_config("/mnt/iusers01/fse-ugpgt01/phy01/n88471km/ClassificationMinimal/HepSetReg/configs/"+script_arguments.config_file,"predict")

for target_feature in config["features"]["target"]:

    #Read out true values and predictions seperately
    #The dataframe contains key:value dict pairs so each value must be extracted to give plottable values
    true_values = np.array([pair[target_feature] for pair in inference_dataframe["targets"]])
    predicted_values = np.array([pair[target_feature] for pair in inference_dataframe["predictions"]])

    #Create the plot figure, constrained layout prevents overlap
    fig = plt.figure(figsize=(6.4,6.4),layout="constrained")

    #Split the figure into two subfigures, one for each row
    subfigs = fig.subfigures(2,1)

    #Name the subfigures
    top_subfig = subfigs[0]
    bottom_subfig = subfigs[1]

    #The top row is only the histogram plot
    ax_hist = top_subfig.add_subplot()

    #The bottom row contains both 2d histogram type plots
    ax_hist_2d = bottom_subfig.add_subplot(1,2,1)
    ax_kde_contour = bottom_subfig.add_subplot(1,2,2)

    #Plot title
    plot_title = "Predictions vs Truth for " + target_feature

    #If the run name is provided, add to title
    if script_arguments.run_name != "":
        plot_title += ", Run: "
        plot_title += script_arguments.run_name

    fig.suptitle(plot_title)

    num_bins = config["binning"][target_feature]["num_bins"]

    bin_range = (0,num_bins+1)

    #Plot a histogram of both the true and predicted values
    ax_hist.hist(true_values,bins=num_bins,range=bin_range,histtype="step",label="Truth")
    ax_hist.hist(predicted_values,bins=num_bins,range=bin_range,histtype="step",label="Prediction")

    #Set histogram labels
    ax_hist.set_xlabel(target_feature + " bin")
    ax_hist.set_ylabel("Counts")

    #Create histogram legend
    ax_hist.legend()

    #Histogram subplot title
    ax_hist.set_title(target_feature + " counts")

    #Plot a 2d histogram of the predictions against the true values
    (h, xedges,yedges,hist_2d_image) = ax_hist_2d.hist2d(true_values, predicted_values, bins=num_bins, range=(bin_range,bin_range),cmap="plasma")

    #Fix the bin edges showing in the .svg plot
    plt.rcParams["savefig.dpi"] = 1000
    hist_2d_image.set_rasterized(True)

    #Plot perfect diagonal line for reference
    ax_hist_2d.plot(bin_range,bin_range,"--w")

    #Set histogram labels
    ax_hist_2d.set_xlabel("True " + target_feature + " bin")
    ax_hist_2d.set_ylabel("Predicted " + target_feature + " bin")

    # https://stackoverflow.com/questions/19390320/scatterplot-contours-in-matplotlib

    #Gaussian KDE function
    k = gaussian_kde((true_values,predicted_values))

    #Values used to get height for contour map
    xi, yi = np.mgrid[0:num_bins+1:num_bins*1j, 0:num_bins+1:num_bins*1j]

    #1D contour map height
    zi = k(np.vstack([xi.flatten(), yi.flatten()]))

    #Normalise height
    #The values represent 1 - (percent of points inside contour)/100
    #Eg. 0.1 is 90% of points inside contour
    normalised_zi = (zi-np.min(zi))/(np.max(zi)-np.min(zi))

    #Make height values into a 2d array with the same shape as the bins
    zi_2d = np.reshape(normalised_zi,(num_bins,num_bins))

    #Gaussian KDE heatmap/colourmap
    ###ax_kde_contour.pcolormesh(xi, yi, zi.reshape(xi.shape))

    #Plot filled 90% contour
    kde_filled_contours = ax_kde_contour.contourf(xi,yi,zi_2d,[0.1,1],colors="red",alpha=0.5)

    #Plot unfilled 90& contour (for label)
    kde_unfilled_contours = ax_kde_contour.contour(xi,yi,zi_2d,[0.1],colors="red",alpha=1)

    #Custom formatter for contour labels to convert contour values to percentages
    def contour_fmt(contour_value):
        percent = (1-contour_value)*100
        s = f"{percent:.1f}"
        if s.endswith("0"):
            s = f"{percent:.0f}"
        return rf"{s} \%" if plt.rcParams["text.usetex"] else f"{s} %"

    #Label contours
    ax_kde_contour.clabel(kde_unfilled_contours,kde_unfilled_contours.levels,fmt=contour_fmt,colors="black")

    #Plot perfect diagonal line for reference
    ax_kde_contour.plot(bin_range,bin_range,"--k")

    #Set contour labels
    ax_kde_contour.set_xlabel("True " + target_feature + " bin")
    ax_kde_contour.set_ylabel("Predicted " + target_feature + " bin")

    #Create shared title between bottom two plots
    bottom_subfig.suptitle("Distribution of predictions relative to true values")

    #Save plot
    plt.savefig(script_arguments.plot_stem+"_"+target_feature+".svg")

    #Let the user know the plot is finished
    print("Plot successful!")

    #Write the training info to a file
    if script_arguments.log_file != "":
        with open(script_arguments.log_file,"w") as writefile:

            #Run name at the top
            writefile.write(script_arguments.run_name+"\n")

            #Config used
            if script_arguments.config_file != "":
                writefile.write("Config used: "+script_arguments.config_file+"\n")

            #Hyperparameter value
            if script_arguments.hyperparameter_name != "":
                writefile.write(script_arguments.hyperparameter_name+": "+script_arguments.hyperparameter_value+"\n")

            #MAE value
            if script_arguments.accuracy_string != "":
                writefile.write(script_arguments.accuracy_string+"\n")

            #Training time
            if script_arguments.training_time != "":
                writefile.write("Training time: "+script_arguments.training_time+"\n")

            #Number of epochs
            if script_arguments.num_epochs != "":
                writefile.write("Number of training epochs: "+script_arguments.num_epochs+"\n")

    
