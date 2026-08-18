
"""
Author: Quang Thanh Dang <tqd@dhigroup.com>
"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,AdaBoostRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import r2_score, mean_absolute_error,mean_squared_error,median_absolute_error,max_error,explained_variance_score 
from sklearn.model_selection import LearningCurveDisplay
from sklearn.model_selection import GroupShuffleSplit,ShuffleSplit
from sklearn.inspection import DecisionBoundaryDisplay

import numpy as np
import math

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib as mpl
from matplotlib import image

import multiprocessing 
import tqdm


# Support functions
# Generate tide and rain pairs for input features.
def tide_rain_gen():
    """
    Generate tide and rain pairs for input features.
    """
    Tide = {}
    Rain = {}
    for r in range(0,310,10):
        Rain[str(r).zfill(3)] = r
    for t in range(-20,32,2):
        Tide[str(t).zfill(3)] = t/10
    tide_rain = []
    for t,val_t in Tide.items():
        for r,val_r in Rain.items():      
                row = [val_t,val_r]
                tide_rain.append(row)
    return np.array(tide_rain)

def rmse(y_true,y_predict):
    """
    calculate RMSE from MSE
    """    
    return mean_squared_error(y_true,y_predict,squared=False)


class TrainInundationData():
    """Train inundation data class
    """
    LONG_NAMES = ['AdaBoost','Decision Tree','Gaussian Process','Key Nearest Neighbors','Linear Discriminant Analysis','Naive Bayes','Neural Net','Random Forest','SVM']
    SHORT_NAMES = [ 'AB','DT','GP','KNN','LDA','NB','NN','RF','SVM'] 
    REGRESSOR = [    
            AdaBoostRegressor(),
            DecisionTreeRegressor(),
            GaussianProcessRegressor(),
            KNeighborsRegressor(),
            LinearDiscriminantAnalysis(),
            GaussianNB(),
            MLPRegressor(max_iter=10000),
            RandomForestRegressor(),
            SVR(),   
    ]
    SCORE_METRIC = [r2_score,mean_absolute_error,mean_squared_error,rmse,median_absolute_error,max_error,explained_variance_score]
    #DATA_PATH = r'C:\Users\test\OneDrive\_ML\_FINAL_v0\ml\py\_CodeOcean\data\output\inundation_data.npy'
    #input features is tide and rain
    TIDE_RAIN = tide_rain_gen()
    
    X = StandardScaler().fit_transform(TIDE_RAIN)

    
    def __init__(self,input_data,output_folder,number_of_domains=1,test_ml = False):
        print('data loading...')
        self.data = np.load(input_data)
        self.number_of_domains = number_of_domains
        self.input_data = input_data
        self.output_folder = output_folder
 
        # find max spatial extend of inundation points for scenarios with: tide 2m rain 200m 
        bound_tide_rain = np.array([[2,200]])
        index = np.argwhere(np.all(self.TIDE_RAIN == bound_tide_rain,axis=1))
        ind_val = index.item(0)
        index_arr = self.data[:,:,ind_val]
        index_arr = np.argwhere(index_arr>=0.01)

        self.index_arr = index_arr
        
        if test_ml:
            # for testing purpose with 4 points
            self.index_arr = index_arr[0:3]
        

        # split array if using multi-threading
        self.list_of_split = np.array_split(self.index_arr,self.number_of_domains)
        self.list_of_file = []
 
    def train_data_for_score_table(self,index_array,domain_index):
            """
            Train data and write score of all ML models to csv file
            """   
            #print('Train and write score to csv file ...')
            i = 1  # index of points
            filename = f'{self.output_folder}/t_score_{str(domain_index)}.csv'
            #self.list_of_file.append(filename)
            f = open(filename, 'w')
            #print(domain_index)
            for r in index_array:
                print(domain_index,':',i,r)        
                f.write(str(i)+',')
                i=i+1
                row = r[0]
                col = r[1]

                point_data = self.data[row,col,:]                   
                # convert from m to cm 
                y = np.ravel(point_data)*100
                y = y.astype(int)                  
                group = y
                groups = (group > 0)
                f.write(str(row) + ',' + str(col) + ',')           
                for name, regr in zip(self.SHORT_NAMES, self.REGRESSOR):             
                    #do 5 times
                    list_value =[]
                    for rep in range(5):
                        list_value.append([])
                        X_train, X_test, y_train, y_test = train_test_split(self.X, y, test_size=0.3,stratify=groups)
                        regr.fit(X_train, y_train)      
                        y_pred = regr.predict(X_test)
                        for sco in self.SCORE_METRIC:
                            sco_val = (sco(y_test,y_pred))
                            list_value[rep].append(sco_val)
                    
                    #calculate average
                    vals = np.mean(list_value, axis=0)
                    list_vals = vals.tolist()
                    f.write(name+',')
                    for val in list_vals:                
                        w_string = f'{val:.4f}'+','
                        f.write(w_string)                    
                f.write('\n')
            f.close()

            return



    def plot_learning_curve_for_a_point(self,depth_data): 
        """
        Plot learning curve at a certain point for all ML models
        """              
        y = depth_data
        y = np.ravel(y)*100
        y = y.astype(int) 
        #group = y
        #groups = (group > 0)
        
        figure = plt.figure(figsize=(24, 24),dpi=400)
        plt.rcParams.update({'font.size': 12})
        #linecolor = ['orange','limegreen','royalblue','blue','magenta','olive','lightgreen','cyan','steelblue']

        i=1
        for name, regr in zip(self.SHORT_NAMES, self.REGRESSOR):
            common_params = {
                    "X": self.X,
                    "y": y,
                    "train_sizes": [0.1, 0.2,0.3, 0.4, 0.5,0.6,0.7,0.8,0.9, 1.],
                    "cv": ShuffleSplit(n_splits=10, test_size=0.2, random_state=1),
                    "score_type": "both",
                    "n_jobs": 4,
                    "line_kw": {"marker": "o"},
                    "std_display_style": "fill_between",
                    "score_name": "R2 Score",
                    }
            ax = plt.subplot(3, 3, i)

            LearningCurveDisplay.from_estimator(regr, **common_params, ax=ax,scoring='r2')           
            ax.set_title(f'Learning Curve for {name}')
            plt.legend(loc='lower right')
 
            i = i+1

        plt.tight_layout()
        #plt.show() 
        plt.savefig(fname=f'{self.output_folder}/learning_curve.png',format='png')
        return


    def plot_score_at_point(self,depth_data,singletidevalue = 0):  
        """
        Plot score  at a certain point for all ML models at fix tide value in meter
        """            
        y = depth_data
        y = np.ravel(y)*100
        y = y.astype(int)       
        group = y
        groups = (group > 0)
   
        figure = plt.figure(figsize=(24, 24),dpi=400)
        
        plt.rcParams.update({'font.size': 12})

        x_min, x_max = self.X[:, 0].min(), self.X[:, 0].max()
        y_min, y_max = self.X[:, 1].min(), self.X[:, 1].max()
        x_min = -2
        x_max = 2
        y_min = -5
        y_max = 85

        #iterrate array tide X tide, rain
        xxx = []
        yyy = []
        for index,tr in enumerate(self.TIDE_RAIN):
            if tr[0] == singletidevalue:
                xxx.append([singletidevalue,tr[1]])
                yyy.append(y[index]) 

        scaler = StandardScaler()
        scaler.fit(self.TIDE_RAIN)
        yyy = np.array(yyy)
        xxx = np.array(xxx)
        xxx = scaler.transform(xxx)

        linecolor = ['orange','limegreen','royalblue','blue','magenta','olive','lightgreen','cyan','steelblue']
        
        # Train data
        i=1
        for name, regr in zip(self.SHORT_NAMES, self.REGRESSOR):
            #X_train, X_test, y_train, y_test = train_test_split(self.X, y, test_size=0.3,stratify=groups) #stratify=groups
            regr.fit(self.X, y)
            x_predict = np.linspace(0,300,100)
            tide = np.full(x_predict.shape,singletidevalue)
            inputarr =np.column_stack((tide, x_predict))
            inputarr = scaler.transform(inputarr)
            y_predict = regr.predict(inputarr)
            yscorevalue = regr.predict(self.X) 
            score_metric = [
                    r2_score,
                    mean_absolute_error,
                    rmse,
                    ]
            scores = []
            for sco in score_metric:
                    sco_val = (sco(yscorevalue,y))
                    sco_val = math.floor(sco_val * 1000)/1000.0
                    if sco_val == 1: sco_val = 0.999
                    if sco_val == 0: sco_val = 0.001
                    scores.append(sco_val)
            #plot
            ax = plt.subplot(3, 3, i)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.xaxis.grid(True, which='major',linestyle='--')
            ax.yaxis.grid(True, which='major',linestyle='--')
            linestyle = ['dotted','dashed','dashdot','dotted','dashed','dashdot','dotted','dashed','dashdot']
            li=ax.plot(inputarr[:,1],y_predict,label = name,lw = 3,color=linecolor[i-1])           
            ax.set_ylabel("Depth [cm]")
            i = i+1
            t=ax.text(
                        x_max - 0.3,
                        y_min + 5,
                        f"R2={scores[0]:1.3f}\n MAE={scores[1]:1.3f}\n RMSE={scores[2]:1.3f}",
                        horizontalalignment="right",
                    )
            t.set_bbox(dict(facecolor='w', alpha=0.9, edgecolor='grey'))
            po=ax.scatter(xxx[:,1],yyy,zorder=2,c = 'r',alpha = 0.7)
        
            ax.set_xlabel("Normalized Rain [-]")
            ax.set_ylabel("Depth [cm]")
            plt.legend()
            
        plt.tight_layout()
        #plt.show() 
        plt.savefig(fname=f'{self.output_folder}/score_at_point_fix_tide_value.png',format='png')
        return


    def plot_ML_models_vs_data_3D(self,depth_data): 
        """
        Plot data in point and prediction mesh in 3D
        """         
        y = depth_data
        y = np.ravel(y)*100
        y = y.astype(int)       
        group = y
        groups = (group > 0)
        
        figure = plt.figure(figsize=(15, 15),dpi=400)
        
        plt.rcParams.update({'font.size': 10})
        cm = plt.cm.RdBu
        cm_bright = ListedColormap(["#FF0000", "#0000FF"])
        cmap = 'turbo'

        #Surface plot
        x_min, x_max = self.X[:, 0].min(), self.X[:, 0].max()
        y_min, y_max = self.X[:, 1].min(), self.X[:, 1].max()
        xgrid = np.linspace(x_min,x_max,26)
        ygrid = np.linspace(y_min,y_max,31)
        Xmesh,Ymesh = np.meshgrid(xgrid,ygrid) 

        k = 1
        #train 
        for name, regr in zip(self.SHORT_NAMES, self.REGRESSOR):
            regr.fit(self.X, y)       
            xgrid = np.linspace(x_min,x_max,100)
            ygrid = np.linspace(y_min,y_max,100)
            Xmesh,Ymesh = np.meshgrid(xgrid,ygrid)
            Z = np.empty([Xmesh.shape[0],Xmesh.shape[1]])
            for i in range(Xmesh.shape[0]):
                    for j in range(Xmesh.shape[1]):
                            np_value = regr.predict([[Xmesh[i,j],Ymesh[i,j]]])
                            Z[i,j] = np_value.item()
            ax = plt.subplot(3, 3, k, projection='3d')
            ax.plot_surface(Xmesh, Ymesh, Z, cmap=cmap,alpha=0.85)
            
            # Plot all points
            ax.scatter(
                self.X[:, 0], self.X[:, 1],y, c=y, cmap=cmap, edgecolors="k",alpha=1
            )

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_xlabel("Normalized Tide [-]")
            ax.set_ylabel("Normalized Rain [-]")
            ax.set_zlabel("Depth [cm]")
            ax.set_title(name)       
            k = k +1        
            ax.view_init(20, -130)
        plt.tight_layout()
        #plt.show() 
        plt.savefig(fname=f'{self.output_folder}/ML_models_vs_Data_3D_NNNN.png',format='png')
        return



    def plot_decision_boundaries(self,depth_data):  
        """
        Plot data and prediction mesh in 2D
        """          
        y = depth_data
        y = np.ravel(y)*100
        y = y.astype(int)
        group = y
        groups = (group > 0)
        X_train, X_test, y_train, y_test = train_test_split(self.X, y, test_size=0.3,stratify=groups,random_state=1)  # stratify=groups
        figure = plt.figure(figsize=(25, 10),dpi=400)
        i = 1
        cm = plt.cm.RdBu
        cm_bright = ListedColormap(["#FF0000", "#0000FF"])
        cmap = 'turbo'
        plt.rcParams.update({'font.size': 10})
        
        ax = plt.subplot(2, 5, 1)  
                    
        ax.set_title("Input data")
        xplt = ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=cmap, alpha=1,)  # edgecolors="k"
        ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=cmap, alpha=1, edgecolors="k")

               
        x_min, x_max = self.X[:, 0].min() - 0.25, self.X[:, 0].max() + 0.25
        y_min, y_max = self.X[:, 1].min() - 0.25, self.X[:, 1].max() + 0.25
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='box')           
        ax.set_xlabel("Normalized Tide [-]")
        ax.set_ylabel("Normalized Rain [-]")
    
                
        i = 2
        for name, regr in zip(self.SHORT_NAMES, self.REGRESSOR):
            
            ax = plt.subplot(2, 5, i)
            
            regr.fit(self.X, y)
            DecisionBoundaryDisplay.from_estimator(
                regr, self.X, cmap=cmap, alpha=0.8, ax=ax, eps=0,grid_resolution=400
            )

            # Plot the training points
            ax.scatter(
                X_train[:, 0], X_train[:, 1], c=y_train, cmap=cmap, alpha=1,  # edgecolors="k"
            )
            # Plot the testing points
            ax.scatter(
                X_test[:, 0],
                X_test[:, 1],
                c=y_test,
                cmap=cmap,
                edgecolors="k",
                alpha=1,
            )
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_xlabel("Normalized Tide [-]")
            ax.set_ylabel("Normalized Rain [-]")
            ax.set_title(name)
            
            ax.set_aspect('equal', adjustable='box')    
            i += 1

        plt.tight_layout()
        #plt.show()
        plt.savefig(fname=f'{self.output_folder}/decision_boundaries.png',format='png')
        return 

    def train_map(self,output_file,model_short_name = 'DT',tide_rain_value = [[1.5,55]]):
        """
        Train and plot generated inundation map.
        model_short_name one from this list ['AB' ,'DT','GP','KNN','LDA','NB','NN','RF','SVM']
        tide_rain_value = [[{tide in },{rain in mm}]]
        """         
        
        ml_model = self.REGRESSOR[self.SHORT_NAMES.index(model_short_name)]
        
        scl = StandardScaler()
        scl.fit(self.TIDE_RAIN)
        x_predict = scl.transform(tide_rain_value)
        
        #size of the inundation map
        xsize = 1107
        ysize = 1513  
        grid2D = np.zeros((xsize,ysize))
        #print(self.index_arr.shape[0])
        i=0
        print('iterating index array...')
        for k,r in zip(tqdm.tqdm(range(self.index_arr.shape[0])),self.index_arr):
            #for r in self.index_arr:
            #print(r)        
            #f.write(str(i)+',')
            #i=i+1
            row = r[0]
            col = r[1]
            point_data = self.data[row,col,:]
            y = np.ravel(point_data)*100        
            trained_model = ml_model.fit(self.X,y)
            grid2D[row,col]  = trained_model.predict(x_predict)[0]
            i=i+1
            #print(i)
        #save grid to numpy for plot latter
        np.save(f'{self.output_folder}/{output_file}_{model_short_name}',grid2D)
        return


def run_train_to_csv(input_data,output_folder,test_ml=True):
    """
    Run training and write score to to csv file. 
    """     
    train_data = TrainInundationData(input_data,output_folder,number_of_domains=1,test_ml=test_ml)  # set test_ml=True if want to run test for some points
    
    list_of_split = train_data.list_of_split 
    procs = []

    for index, arr in enumerate(list_of_split):
        filename = f'{output_folder}/t_score_{str(index)}.csv'
        train_data.list_of_file.append(filename)
        p = multiprocessing.Process(target=train_data.train_data_for_score_table, args=(arr, index))
        procs.append(p)
        p.start()
    
    # complete the process
    for proc in procs:
        proc.join()

    # combine output file
    print('merging csv file...')
    with open(f'{output_folder}/t_score_data.csv', 'w', encoding='utf-8') as output_file:
        for file in train_data.list_of_file:
            with open(file, 'r', encoding='utf-8') as input_file:
                for line in input_file:
                    output_file.write(line)   
    return

if __name__ == '__main__':   
    input_data = '../data/processed_data/inundation_data.npy'
    output_folder = '../results'
    
    print('train data and write score to csv file')
    # note : this run take long duration could be several days, using threading can be faster 
    # test_ml = True here for testing purpose. The final result is in data/processed_data/score_data.csv
    run_train_to_csv(input_data,output_folder,test_ml=True)
    
    #plot training information
    train_data = TrainInundationData(input_data,output_folder,number_of_domains=1)
       
    # This train and create a map save to numpy array, will take 5-20 minutes depends on ML models
    print('Train data and write a map to numpy array')
    train_data.train_map('map_t_15_r_55_created_by')
    
    #plot some training information   
    print('Plot learning curve for a point')    
    test_point_data = train_data.data[415,462,:]
    train_data.plot_learning_curve_for_a_point(test_point_data)
    
    test_point_data = train_data.data[579,747,:] 
    print('Plot score at a point')
    train_data.plot_score_at_point(test_point_data)
    
    print('Plot ML models vs data in 3D mesh') 
    train_data.plot_ML_models_vs_data_3D(test_point_data)
    
    print('Plot ML models vs data in 2D') 
    train_data.plot_decision_boundaries(test_point_data)
    
    
    
    

 

    

