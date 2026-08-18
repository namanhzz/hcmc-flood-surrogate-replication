"""
Pre processing mike dfs2 data
Author: Quang Thanh Dang <tqd@dhigroup.com>
"""
import mikeio
import numpy as np
import os

def convert_dfs2_to_npy(input_folder,ouput_folder):
    """
    Read dfs2 files in the folder and convert to numpy array
    File name pattern: 'T000_R100.dfs2' where T is tide level from -2 to 3 and R is rain from 0 to 310
    """ 
    tide_dict = {}
    rain_dict = {}
    for r in range(0,310,10):
        rain_dict[str(r).zfill(3)] = r/200
    for t in range(-20,32,2):
        tide_dict[str(t).zfill(3)] = t/10
    filenames = []
    for t,val_t in tide_dict.items():
        for r,val_r in rain_dict.items():      
                name = 'T' + t + '_' + 'R' + r
                filenames.append(name)

    list_of_arr = [] 
    for file in filenames:
        #print(file)
        ds = mikeio.read(os.path.join(input_folder,file +'.dfs2'))
        depth_data = ds['Maximum water depth']
        list_of_arr.append(depth_data[0].values)

    final_arr = np.dstack(list_of_arr)     
    data = np.nan_to_num(final_arr)
    #print('save data')
    np.save(os.path.join(ouput_folder,'inundation_data'),data)

if __name__ == '__main__':    
    input_folder = '../data/raw_dfs2_mike_results'
    ouput_folder = '../results'
    print('convert dfs2 to numpy ...')
    convert_dfs2_to_npy(input_folder,ouput_folder)
    

    
