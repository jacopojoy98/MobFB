import numpy as np
import matplotlib.pyplot as plt
import os 

def binaryToDecimal(binary):

    decimal, i = 0, 0
    while(binary != 0):
        dec = binary % 10
        decimal = decimal + dec * pow(2, i)
        binary = binary//10
        i += 1
    return decimal

def extract_args(exp):
    args = []
    for char in exp:
        try:
            s = int(char)
            args.append(s)
        except:
            pass
    week = args[0]
    day = args[1]
    IMN = args[2]
    ggcn = args[3] 
    return week,day,IMN,ggcn 

def find_acc(string, acc):
    start_idx = string.find(acc) + len(acc)+1
    res = string[start_idx:start_idx+5]
    return float(res)

def extract_results(exp):
    results = []
    exp_dir =os.path.join(results_dir,exp)
    with open(os.path.join(exp_dir,"best.txt"),"r") as file :
        for line in file.readlines():
            if line[:4] == "test":
                for acc in ["Acc@20:","Acc@10:","Acc@5:","Acc@1:"]:
                    results.append(find_acc(line, acc))
    return results[3]

def single_run_binary_visualization(results_dir,png_name):
    fig, ax = plt.subplots(2,2)
    mean_F = [[0,0],[0,0]]
    mean_T = [[0,0],[0,0]]
    strings = [["week","day"],["IMN","ggcn"]]

    for j, exp in enumerate(os.listdir(results_dir)): 
        print(exp)      
        if exp == "week1day1IMN1ggcn1seed101-2-10":
            continue
        week,day,IMN,ggcn = extract_args(exp)
        bool_matrix = [[week,day],[IMN,ggcn]]
        results = extract_results(exp)
        x_ax = binaryToDecimal(1000*week+100*day+10*IMN+ggcn)
        
        for i in range(2):
            for j in range(2):
                if bool_matrix[i][j]:
                    color = "red"
                    shape = "*"
                    mean_T[i][j] += results
                else:
                    color = "blue"
                    shape = "o"
                    mean_F[i][j] += results 
                ax[i][j].scatter(x_ax ,results, c=color, marker=shape )
                ax[i][j].title.set_text(strings[i][j])
    for i in range(2):
        for j in range(2):
            ax[i][j].hlines(y=2*mean_T[i][j]/len(os.listdir(results_dir)),xmin=0, xmax=15, colors=["red"] )
            ax[i][j].hlines(y=2*mean_F[i][j]/len(os.listdir(results_dir)),xmin=0, xmax=15, colors=["blue"] )
    plt.savefig(png_name+".png")
    

def multiple_seeds_visualization(results_dir, png_name):

    for j, exp in enumerate(os.listdir(results_dir)):       
        week,day,IMN,ggcn = extract_args(exp)
        bool_matrix = [[week,day],[IMN,ggcn]]
        results = extract_results(exp)
        

results_dir = "/home/jcolombini/GaGASAN/GaGASAN-main/TMD_geohashed_NoES_series"

single_run_binary_visualization("/home/jcolombini/GaGASAN/GaGASAN-main/TMD_geohashed_NoES_series", "seeded")

'''
results_dir = "/home/jcolombini/GaGASAN/GaGASAN-main/TMD_geohashed"
fig, ax = plt.subplots(2,2)
bool_arrays = [[[[],[]] ,[[],[]] ], [[[],[]] ,[[],[]]]]
for exp in os.listdir(results_dir):
    week,day,IMN,ggcn = extract_args(exp)
    bool_matrix = [[week,day],[IMN,ggcn]]
    results = extract_results(exp)
    print(results[3])
    for i in range(2):
        for j in range(2):
            bool_arrays[i][j][bool_matrix[i][j]].append(results[3])

for i in range(2):
    for j in range(2):
        print(bool_arrays[i][j][0])
        print(bool_arrays[i][j][1])
        ax[i,j].scatter(bool_arrays[i][j][0], bool_arrays[i][j][1])
                
            
plt.savefig("IMG.png")
'''